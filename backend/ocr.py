import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)
CHARACTERS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_IDX = {char: idx for idx, char in enumerate(CHARACTERS)}
IDX_TO_CHAR = {idx: char for idx, char in enumerate(CHARACTERS)}


def recognize_character(char_image: np.ndarray, model) -> tuple[str, float]:
    try:
        if char_image is None or char_image.size == 0:
            return "?", 0.0

        char_image_rgb = cv2.cvtColor(char_image, cv2.COLOR_BGR2RGB)

        # Color normalization - remove sepia/tints
        lab = cv2.cvtColor(char_image_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        a_mean = np.mean(a)
        b_mean = np.mean(b)
        color_deviation = abs(a_mean - 128) + abs(b_mean - 128)
        if color_deviation > 20:
            logger.info(
                f"Color tint detected (deviation={color_deviation:.1f}), normalizing..."
            )
            a = np.full_like(a, 128)
            b = np.full_like(b, 128)
            lab = cv2.merge((l, a, b))
            char_image_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        # Adaptive gamma correction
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
            table = np.array(
                [((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]
            ).astype(np.uint8)
            char_image_rgb = cv2.LUT(char_image_rgb, table)

        # CLAHE + contrast normalization
        lab = cv2.cvtColor(char_image_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        l = clahe.apply(l)
        a = cv2.normalize(a, None, 100, 155, cv2.NORM_MINMAX)
        b = cv2.normalize(b, None, 100, 155, cv2.NORM_MINMAX)
        lab = cv2.merge((l, a, b))
        char_image_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        # VGG19 inference
        char_image_resized = cv2.resize(char_image_rgb, (128, 128))
        char_image_normalized = char_image_resized.astype("float32") / 255.0
        input_data = np.expand_dims(char_image_normalized, axis=0)
        predictions = model.predict(input_data, verbose=0)
        predicted_idx = int(np.argmax(predictions[0]))
        confidence_val = float(np.max(predictions[0]))
        predicted_char = IDX_TO_CHAR.get(predicted_idx, "?")
        return predicted_char, confidence_val
    except Exception as e:
        logger.error(f"Error recognizing character: {str(e)}")
        return "?", 0.0


def read_trocr(plate, models):
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    if models.trocr is None:
        repo = "microsoft/trocr-base-printed"
        models.trocr = (
            TrOCRProcessor.from_pretrained(repo),
            VisionEncoderDecoderModel.from_pretrained(repo).to(models.device).eval(),
        )
    processor, model = models.trocr
    gray = cv2.cvtColor(np.asarray(plate), cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    clean = Image.fromarray(cv2.fastNlMeansDenoising(binary, None, 10, 7, 21)).convert(
        "RGB"
    )
    pixels = processor(images=clean, return_tensors="pt").pixel_values.to(models.device)
    with torch.inference_mode():
        output = model.generate(
            pixels,
            return_dict_in_generate=True,
            output_scores=True,
            num_beams=1,
            max_new_tokens=20,
        )
        scores = model.compute_transition_scores(
            output.sequences, output.scores, normalize_logits=True
        )
    text = (
        processor.batch_decode(output.sequences, skip_special_tokens=True)[0]
        .replace(" ", "")
        .upper()
    )
    confidence = float(scores.exp().mean()) if text and scores.numel() else 0.0
    return {
        "plate_text": text or "UNREADABLE",
        "ocr_method": "TROCR",
        "num_characters": len(text),
        "character_details": [],
        "ocr_confidence": round(confidence, 4),
        "is_readable": len(text) >= 4 and confidence > 0.5,
    }
