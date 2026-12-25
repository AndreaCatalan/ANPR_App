import base64
import io

import cv2
import numpy as np
from PIL import Image

from .models import LEGACY, Models
from .ocr import read_trocr

if LEGACY:
    from .legacy import recognize_character, segment_characters
else:
    from .ocr import recognize_character
    from .segmentation import segment_characters


def extract_plate_image(
    image: Image.Image, bbox: list[float], padding: int = 5
) -> Image.Image:
    x1, y1, x2, y2 = bbox
    x1 = max(0, int(x1) - padding)
    y1 = max(0, int(y1) - padding)
    x2 = min(image.width, int(x2) + padding)
    y2 = min(image.height, int(y2) + padding)
    return image.crop((x1, y1, x2, y2))


def image_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffered.getvalue()).decode()}"


def cv2_to_base64(cv2_image: np.ndarray) -> str:
    _, buffer = cv2.imencode(".png", cv2_image)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode()}"


def read_plate(plate, models):
    bgr = cv2.cvtColor(np.array(plate), cv2.COLOR_RGB2BGR)
    details = []
    scores = []
    for crop, bounds in segment_characters(bgr):
        char, score = recognize_character(crop, models.classifier)
        scores.append(score)
        details.append(
            {
                "character": char,
                "confidence": round(score, 4),
                "bbox": list(map(int, bounds)),
                "image": cv2_to_base64(crop),
            }
        )
    text = "".join(item["character"] for item in details)
    confidence = (
        sum(scores) / len(scores) if len(scores) >= (1 if LEGACY else 4) else 0.0
    )
    return {
        "plate_text": text or "UNREADABLE",
        "ocr_confidence": round(confidence, 4),
        "num_characters": len(text),
        "character_details": details,
        "ocr_method": "VGG19",
        "is_readable": bool(text) and confidence > 0.5,
    }


def process_image(
    image: Image.Image, models: Models, confidence: float, ocr_method="VGG19"
):
    import torch

    width, height = image.size
    inputs = models.processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        outputs = models.detector(**{k: v.to(models.device) for k, v in inputs.items()})
        results = models.processor.post_process_object_detection(
            outputs, threshold=confidence, target_sizes=[(height, width)]
        )[0]

    detections = []
    for score, label, box in zip(
        results["scores"], results["labels"], results["boxes"]
    ):
        box_coords = box.tolist()
        plate_pil = extract_plate_image(image, box_coords)
        if min(plate_pil.size) < 2:
            continue
        detection = {
            "label": models.detector.config.id2label[label.item()],
            "confidence": round(score.item(), 4),
            "bbox": {
                "x1": round(box_coords[0], 2),
                "y1": round(box_coords[1], 2),
                "x2": round(box_coords[2], 2),
                "y2": round(box_coords[3], 2),
                "width": round(box_coords[2] - box_coords[0], 2),
                "height": round(box_coords[3] - box_coords[1], 2),
            },
            "plate_image": image_to_base64(plate_pil),
            **(
                read_plate(plate_pil, models)
                if ocr_method == "VGG19"
                else read_trocr(plate_pil, models)
            ),
        }
        detections.append(detection)
    return {
        "success": True,
        "num_detections": len(detections),
        "image_dimensions": {"width": width, "height": height},
        "detections": detections,
    }
