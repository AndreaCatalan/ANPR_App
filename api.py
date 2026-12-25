"""
License Plate Detection API with VGG19 Character Recognition and Visualization

Pipeline: RT-DETRv2 → Plate Crop → Character Segmentation → VGG19 Recognition → Visualization
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageDraw, ImageFont
import torch
import torchvision.transforms as transforms
from transformers import AutoImageProcessor, AutoModelForObjectDetection, TrOCRProcessor, VisionEncoderDecoderModel, DetrImageProcessor, RTDetrV2ForObjectDetection
import io
import base64
from typing import List, Dict, Tuple, Optional
import logging
import cv2
import numpy as np
import os
try:
    import tensorflow as tf
    import tf_keras as keras
except ImportError:
    tf = None
    keras = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
if tf is not None:
    tf.get_logger().setLevel('ERROR')

app = FastAPI(title="License Plate Detection API with VGG19 OCR")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

model = None
image_processor = None
char_model = None
trocr_processor = None
trocr_model = None
device = None

MODEL_REPO = "ranm26/rtdetr-v2-setup8"
VGG19_REPO = "ranm26/my-vgg19-classifier-v3"
TROCR_REPO = "microsoft/trocr-base-printed"
CONFIDENCE_THRESHOLD = 0.25

CHARACTERS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
CHAR_TO_IDX = {char: idx for idx, char in enumerate(CHARACTERS)}
IDX_TO_CHAR = {idx: char for idx, char in enumerate(CHARACTERS)}

import keras

def load_keras_vgg19_model(model_path: str):
    logger.info(f"Loading model with keras.models.load_model(compile=False)...")
    try:
        model = keras.models.load_model(model_path, compile=False)
        logger.info("✓ Model loaded successfully!")
        return model
    except Exception as e:
        logger.error(f"✗ Load failed: {str(e)[:100]}")
        exit(1)

@app.on_event("startup")
async def load_models():
    global model, image_processor, char_model, trocr_processor, trocr_model, device
    try:
        logger.info("Loading models...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        logger.info("Loading RT-DETRv2 model...")
        try:
            image_processor = AutoImageProcessor.from_pretrained(MODEL_REPO)
        except Exception as e:
            logger.warning(f"AutoImageProcessor failed, trying DetrImageProcessor...")
            image_processor = DetrImageProcessor.from_pretrained(MODEL_REPO)
        model = RTDetrV2ForObjectDetection.from_pretrained(MODEL_REPO)
        model = model.to(device)
        model.eval()
        logger.info("✓ RT-DETRv2 loaded!")
        logger.info(f"Loading VGG19 from {VGG19_REPO}...")
        from huggingface_hub import hf_hub_download
        model_path = hf_hub_download(repo_id=VGG19_REPO, filename="vgg19_v4_final.keras")
        char_model = keras.models.load_model(model_path, compile=False)
        logger.info("✓ VGG19 loaded!")
        logger.info(f"Loading TROCR from {TROCR_REPO}...")
        try:
            trocr_processor = TrOCRProcessor.from_pretrained(TROCR_REPO)
            trocr_model = VisionEncoderDecoderModel.from_pretrained(TROCR_REPO)
            trocr_model.to(device)
            trocr_model.eval()
            logger.info("✓ TROCR loaded!")
        except Exception as e:
            logger.warning(f"TROCR failed to load: {e}")
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        raise


def enhance_dark_plate(plate_image: np.ndarray) -> np.ndarray:
    """Enhance dark/night plates before segmentation."""
    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)
    
    if mean_brightness > 120:
        return plate_image
    
    logger.info(f"Dark plate (brightness={mean_brightness:.1f}), enhancing...")
    
    if mean_brightness < 40:
        logger.info("Extreme darkness detected - applying aggressive enhancement")
        gamma = 4.5
        table = np.array([((i/255.0)**(1.0/gamma))*255 for i in range(256)]).astype(np.uint8)
        plate_image = cv2.LUT(plate_image, table)
        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        logger.info(f"After initial boost: brightness={mean_brightness:.1f}")
    
    gamma = 4.0 if mean_brightness < 50 else (3.0 if mean_brightness < 80 else 2.0)
    table = np.array([((i/255.0)**(1.0/gamma))*255 for i in range(256)]).astype(np.uint8)
    plate_image = cv2.LUT(plate_image, table)
    
    lab = cv2.cvtColor(plate_image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4,4))
    l = clahe.apply(l)
    plate_image = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)
    
    plate_image = cv2.normalize(plate_image, None, 0, 255, cv2.NORM_MINMAX)
    return plate_image


def deskew_plate(plate_image: np.ndarray) -> np.ndarray:
    """Correct plate angle using Hough line detection."""
    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
    
    if lines is not None:
        angles = [np.arctan2(l[0][3]-l[0][1], l[0][2]-l[0][0])*180/np.pi for l in lines]
        valid = [a for a in angles if abs(a) < 45]
        
        if valid:
            angle = np.median(valid)
            h, w = plate_image.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            return cv2.warpAffine(plate_image, M, (w,h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    return plate_image


def get_best_binary(gray: np.ndarray) -> np.ndarray:
    """Try multiple binarization strategies and return the best one."""
    h, w = gray.shape
    candidates = []

    b1 = cv2.threshold(cv2.GaussianBlur(gray,(5,5),0), 0, 255,
                       cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    candidates.append(b1)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    b2 = cv2.threshold(cv2.GaussianBlur(clahe.apply(gray),(5,5),0), 0, 255,
                       cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    candidates.append(b2)

    b3 = cv2.adaptiveThreshold(cv2.GaussianBlur(gray,(5,5),0), 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4)
    candidates.append(b3)

    b4 = cv2.threshold(cv2.GaussianBlur(cv2.equalizeHist(gray),(5,5),0), 0, 255,
                       cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    candidates.append(b4)

    margin = int(h * 0.12)
    for b in candidates:
        b[0:margin, :] = 0
        b[h-margin:h, :] = 0

    def score(binary):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        count = 0
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            ar = cw/float(ch) if ch > 0 else 0
            if (h*0.20 < ch < h*0.90 and w*0.01 < cw < w*0.30 and 0.05 < ar < 1.5):
                count += 1
        return count

    best = max(candidates, key=score)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    return cv2.morphologyEx(best, cv2.MORPH_CLOSE, kernel)


def extract_char_contours(binary: np.ndarray, plate_image: np.ndarray,
                           min_h=0.20, max_h=0.90, min_w=0.01, max_w=0.30,
                           min_ar=0.05, max_ar=1.5, h_diff=0.50, y_diff=0.20):
    """Extract and filter character contours from binary image."""
    img_h, img_w = binary.shape[:2]
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        ar = w/float(h) if h > 0 else 0
        if (img_h*min_h < h < img_h*max_h and
            img_w*min_w < w < img_w*max_w and
            min_ar < ar < max_ar):
            candidates.append((x, y, w, h))

    if not candidates:
        return []

    heights = [c[3] for c in candidates]
    med_h = np.median(heights)
    y_centers = [c[1] + c[3]/2 for c in candidates]
    med_y = np.median(y_centers)

    filtered = [(x,y,w,h) for x,y,w,h in candidates
                if abs(h - med_h) < med_h*h_diff
                and abs((y+h/2) - med_y) < img_h*y_diff]

    filtered.sort(key=lambda c: c[0])

    result = []
    for c in filtered:
        if not result:
            result.append(list(c))
        else:
            prev = result[-1]
            overlap = (prev[0]+prev[2]) - c[0]
            if overlap > prev[2]*0.4:
                nx = min(prev[0], c[0])
                nw = max(prev[0]+prev[2], c[0]+c[2]) - nx
                result[-1] = [nx, prev[1], nw, max(prev[3], c[3])]
            elif c[0] - (prev[0]+prev[2]) > -5:
                result.append(list(c))

    chars = []
    ph, pw = plate_image.shape[:2]
    for x, y, w, h in result:
        pad = 3
        x1 = max(0, x-pad); y1 = max(0, y-pad)
        x2 = min(pw, x+w+pad); y2 = min(ph, y+h+pad)
        img = plate_image[y1:y2, x1:x2]
        if img.size > 0:
            chars.append((img, (x, y, w, h)))
    return chars


def segment_characters(plate_image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """Multi-strategy character segmentation with automatic fallbacks."""
    plate_image = enhance_dark_plate(plate_image)
    plate_image = deskew_plate(plate_image)

    h, w = plate_image.shape[:2]
    if w < 300:
        scale = 300/w
        plate_image = cv2.resize(plate_image, (int(w*scale), int(h*scale)),
                                 interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    binary = get_best_binary(gray)

    param_sets = [
        dict(min_h=0.20, max_h=0.90, min_w=0.01, max_w=0.30, min_ar=0.05, max_ar=1.5, h_diff=0.45, y_diff=0.15),
        dict(min_h=0.15, max_h=0.92, min_w=0.008, max_w=0.35, min_ar=0.04, max_ar=1.8, h_diff=0.55, y_diff=0.20),
        dict(min_h=0.10, max_h=0.95, min_w=0.005, max_w=0.40, min_ar=0.03, max_ar=2.0, h_diff=0.70, y_diff=0.30),
    ]

    for i, params in enumerate(param_sets):
        result = extract_char_contours(binary, plate_image, **params)
        if len(result) >= 4:
            logger.info(f"Contour segmentation (pass {i+1}): {len(result)} chars")
            return result
        logger.info(f"Pass {i+1}: {len(result)} chars, trying looser params...")

    logger.info(f"Contour segmentation failed — returning best attempt")
    result = extract_char_contours(binary, plate_image,
                                   min_h=0.08, max_h=0.95, min_w=0.004, max_w=0.45,
                                   min_ar=0.02, max_ar=2.5, h_diff=0.80, y_diff=0.40)
    return result


def recognize_character(char_image: np.ndarray, model, device: str) -> Tuple[str, float]:
    try:
        if char_image is None or char_image.size == 0:
            return '?', 0.0
        
        char_image_rgb = cv2.cvtColor(char_image, cv2.COLOR_BGR2RGB)
        
        lab = cv2.cvtColor(char_image_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        a_mean = np.mean(a)
        b_mean = np.mean(b)
        color_deviation = abs(a_mean - 128) + abs(b_mean - 128)
        
        if color_deviation > 20:
            logger.info(f"Color tint detected (deviation={color_deviation:.1f}), normalizing...")
            a = np.full_like(a, 128)
            b = np.full_like(b, 128)
            lab = cv2.merge((l, a, b))
            char_image_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        gray = cv2.cvtColor(char_image_rgb, cv2.COLOR_RGB2GRAY)
        mean_bright = np.mean(gray)
        
        if mean_bright < 40:
            gamma = 2.5
        elif mean_bright < 80:
            gamma = 1.8
        elif mean_bright < 120:
            gamma = 1.4
        else:
            gamma = None
        
        if gamma:
            table = np.array([((i/255.0)**(1.0/gamma))*255 for i in range(256)]).astype(np.uint8)
            char_image_rgb = cv2.LUT(char_image_rgb, table)
        
        lab = cv2.cvtColor(char_image_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4,4))
        l = clahe.apply(l)
        a = cv2.normalize(a, None, 100, 155, cv2.NORM_MINMAX)
        b = cv2.normalize(b, None, 100, 155, cv2.NORM_MINMAX)
        lab = cv2.merge((l, a, b))
        char_image_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        char_image_resized = cv2.resize(char_image_rgb, (128, 128))
        char_image_normalized = char_image_resized.astype('float32') / 255.0
        input_data = np.expand_dims(char_image_normalized, axis=0)
        predictions = model.predict(input_data, verbose=0)
        predicted_idx = int(np.argmax(predictions[0]))
        confidence_val = float(np.max(predictions[0]))
        predicted_char = IDX_TO_CHAR.get(predicted_idx, '?')
        return predicted_char, confidence_val
    except Exception as e:
        logger.error(f"Error recognizing character: {str(e)}")
        return '?', 0.0


def recognize_with_trocr(plate_image: Image.Image, processor, model, device: str) -> Tuple[str, float]:
    try:
        if plate_image is None:
            return '', 0.0
        
        img_array = np.array(plate_image)
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        denoised = cv2.fastNlMeansDenoising(binary, None, 10, 7, 21)
        processed_image = Image.fromarray(denoised).convert('RGB')
        
        pixel_values = processor(images=processed_image, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(pixel_values)
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        cleaned_text = generated_text.replace(" ", "").upper()
        
        if cleaned_text:
            valid_chars = sum(1 for c in cleaned_text if c in CHARACTERS)
            confidence = valid_chars / len(cleaned_text)
        else:
            confidence = 0.0
        
        logger.info(f"TROCR: '{cleaned_text}' (conf: {confidence:.4f})")
        return cleaned_text, confidence
    except Exception as e:
        logger.error(f"Error recognizing with TROCR: {str(e)}")
        return '', 0.0


def extract_plate_image(image: Image.Image, bbox: List[float], padding: int = 5) -> Image.Image:
    x1, y1, x2, y2 = bbox
    x1 = max(0, int(x1) - padding); y1 = max(0, int(y1) - padding)
    x2 = min(image.width, int(x2) + padding); y2 = min(image.height, int(y2) + padding)
    return image.crop((x1, y1, x2, y2))


def image_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffered.getvalue()).decode()}"


def cv2_to_base64(cv2_image: np.ndarray) -> str:
    _, buffer = cv2.imencode('.png', cv2_image)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode()}"


def draw_visualization(original_image: Image.Image, detection_result: Dict) -> str:
    """
    Draw visualization with green boxes around plate and characters
    Returns base64 encoded image
    """
    # Convert PIL to OpenCV
    img_cv = cv2.cvtColor(np.array(original_image), cv2.COLOR_RGB2BGR)
    
    if detection_result['num_detections'] == 0:
        # No detection - just return original
        return image_to_base64(original_image)
    
    detection = detection_result['detections'][0]
    bbox = detection['bbox']
    
    # Draw green box around detected plate
    x1, y1 = int(bbox['x1']), int(bbox['y1'])
    x2, y2 = int(bbox['x2']), int(bbox['y2'])
    
    # Green box for plate (thicker line)
    cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 3)
    
    # Draw character boxes if VGG19 was used
    if detection['character_details'] and detection['ocr_method'] == 'VGG19':
        for char_detail in detection['character_details']:
            char_bbox = char_detail['bbox']
            char = char_detail['character']
            conf = char_detail['confidence']
            
            # Calculate absolute position (bbox is relative to plate crop)
            char_x1 = x1 + char_bbox[0]
            char_y1 = y1 + char_bbox[1]
            char_x2 = char_x1 + char_bbox[2]
            char_y2 = char_y1 + char_bbox[3]
            
            # Green box around each character
            cv2.rectangle(img_cv, (char_x1, char_y1), (char_x2, char_y2), (0, 255, 0), 2)
            
            # Put character label above the box
            label = f"{char}"
            
            # Calculate text position (centered above box)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            
            text_x = char_x1 + (char_bbox[2] - text_w) // 2
            text_y = char_y1 - 10
            
            # Black background for text
            cv2.rectangle(img_cv, 
                         (text_x - 2, text_y - text_h - 2), 
                         (text_x + text_w + 2, text_y + baseline + 2), 
                         (0, 0, 0), -1)
            
            # White text
            cv2.putText(img_cv, label, (text_x, text_y), 
                       font, font_scale, (255, 255, 255), thickness)
    
    # Convert back to PIL and return as base64
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    return image_to_base64(pil_img)


def process_image(image: Image.Image, confidence_threshold: float = CONFIDENCE_THRESHOLD, ocr_method: str = "VGG19") -> Dict:
    try:
        if image.mode != "RGB":
            image = image.convert("RGB")
        width, height = image.size
        
        # Keep original for visualization
        original_image = image.copy()
        
        inputs = image_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        target_sizes = torch.tensor([[height, width]])
        results = image_processor.post_process_object_detection(
            outputs, threshold=confidence_threshold, target_sizes=target_sizes)[0]
        
        detections = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            box_coords = [coord.item() for coord in box]
            plate_pil = extract_plate_image(image, box_coords)
            recognized_text = ""
            character_details = []
            avg_char_confidence = 0.0
            num_characters = 0

            if ocr_method == 'TROCR' and trocr_processor is not None and trocr_model is not None:
                recognized_text, avg_char_confidence = recognize_with_trocr(
                    plate_pil, trocr_processor, trocr_model, device)
                num_characters = len(recognized_text)
                logger.info(f"TROCR: {recognized_text} ({avg_char_confidence:.4f})")

            elif ocr_method == 'VGG19' and char_model is not None:
                plate_cv2 = cv2.cvtColor(np.array(plate_pil), cv2.COLOR_RGB2BGR)
                character_segments = segment_characters(plate_cv2)
                num_characters = len(character_segments)

                if len(character_segments) >= 4:
                    char_confidences = []
                    for char_img, char_bbox in character_segments:
                        char, conf = recognize_character(char_img, char_model, device)
                        recognized_text += char
                        char_confidences.append(conf)
                        character_details.append({
                            "character": char,
                            "confidence": round(conf, 4),
                            "bbox": list(char_bbox) if isinstance(char_bbox, tuple) else char_bbox,
                            "image": cv2_to_base64(char_img)
                        })
                    avg_char_confidence = sum(char_confidences) / len(char_confidences) if char_confidences else 0.0
                    logger.info(f"VGG19: {recognized_text} ({avg_char_confidence:.4f})")

                elif trocr_processor is not None and trocr_model is not None:
                    logger.info(f"VGG19 found only {len(character_segments)} chars — falling back to TrOCR...")
                    recognized_text, avg_char_confidence = recognize_with_trocr(
                        plate_pil, trocr_processor, trocr_model, device)
                    num_characters = len(recognized_text)
                    for char in recognized_text:
                        character_details.append({
                            "character": char,
                            "confidence": round(avg_char_confidence, 4),
                            "bbox": [0, 0, 10, 10],
                            "image": ""
                        })
                    logger.info(f"TrOCR fallback: {recognized_text} ({avg_char_confidence:.4f})")
                else:
                    logger.warning("VGG19 segmentation failed and TrOCR not available")
            else:
                logger.warning(f"OCR model not available for method: {ocr_method}")

            detection = {
                "label": model.config.id2label[label.item()],
                "confidence": round(score.item(), 4),
                "bbox": {
                    "x1": round(box_coords[0], 2), "y1": round(box_coords[1], 2),
                    "x2": round(box_coords[2], 2), "y2": round(box_coords[3], 2),
                    "width": round(box_coords[2]-box_coords[0], 2),
                    "height": round(box_coords[3]-box_coords[1], 2)
                },
                "plate_image": image_to_base64(plate_pil),
                "plate_text": recognized_text if recognized_text else "UNREADABLE",
                "ocr_confidence": round(avg_char_confidence, 4),
                "num_characters": num_characters,
                "character_details": character_details,
                "ocr_method": ocr_method,
                "is_readable": len(recognized_text) > 0 and avg_char_confidence > 0.5
            }
            detections.append(detection)
        
        # Create final result with visualization
        result = {
            "success": True,
            "num_detections": len(detections),
            "image_dimensions": {"width": width, "height": height},
            "detections": detections
        }
        
        # Add visualized image
        result["visualized_image"] = draw_visualization(original_image, result)
        
        return result
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise


@app.get("/")
async def root():
    return {"status": "ok", "message": "License Plate Detection API", "device": device,
            "vgg19_loaded": char_model is not None, "trocr_loaded": trocr_model is not None}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "detection_model_loaded": model is not None,
            "vgg19_loaded": char_model is not None, "trocr_loaded": trocr_model is not None, "device": device}


@app.post("/detect")
async def detect_license_plate(file: UploadFile = File(...),
                                confidence: float = CONFIDENCE_THRESHOLD,
                                ocr_method: str = "VGG19"):
    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        if not 0.0 <= confidence <= 1.0:
            raise HTTPException(status_code=400, detail="Confidence must be between 0.0 and 1.0")
        if ocr_method not in ["VGG19", "TROCR"]:
            raise HTTPException(status_code=400, detail="OCR method must be VGG19 or TROCR")
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        results = process_image(image, confidence_threshold=confidence, ocr_method=ocr_method)
        return JSONResponse(content=results)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in detect endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect/batch")
async def detect_batch(files: List[UploadFile] = File(...),
                       confidence: float = CONFIDENCE_THRESHOLD,
                       ocr_method: str = "VGG19"):
    try:
        if len(files) > 10:
            raise HTTPException(status_code=400, detail="Maximum 10 images per batch")
        if ocr_method not in ["VGG19", "TROCR"]:
            raise HTTPException(status_code=400, detail="OCR method must be VGG19 or TROCR")
        results = []
        for file in files:
            try:
                if not file.content_type.startswith("image/"):
                    results.append({"filename": file.filename, "success": False, "error": "Invalid file type"})
                    continue
                contents = await file.read()
                image = Image.open(io.BytesIO(contents))
                detection_result = process_image(image, confidence_threshold=confidence, ocr_method=ocr_method)
                detection_result["filename"] = file.filename
                results.append(detection_result)
            except Exception as e:
                results.append({"filename": file.filename, "success": False, "error": str(e)})
        return JSONResponse(content={"success": True, "total_images": len(files), "results": results})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)