"""Original 96px VGG19 pipeline from the March root API."""

import logging
from typing import List, Tuple

import cv2
import numpy as np

from .ocr import IDX_TO_CHAR

logger = logging.getLogger(__name__)


def build_vgg19_model():
    """Build the original 96-pixel classifier."""
    import keras

    base_model = keras.applications.VGG19(
        weights=None, include_top=False, input_shape=(96, 96, 3)
    )

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(96, 96, 3)),
            base_model,
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(512, activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.4),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(36, activation="softmax"),
        ]
    )
    return model


def preprocess_plate_for_segmentation(plate_image: np.ndarray) -> np.ndarray:
    """
    Preprocess license plate image for character segmentation

    Args:
        plate_image: BGR image from OpenCV

    Returns:
        Binary image ready for contour detection and ratio for spatial normalization when cropping each character
    """
    # Grayscale & Resize
    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    target_h = 200
    ratio = target_h / gray.shape[0]
    gray = cv2.resize(
        gray, (int(gray.shape[1] * ratio), target_h), interpolation=cv2.INTER_CUBIC
    )

    # Normalize the contrast of the image
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    # CLAHE utilization to enhance the image details
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Blur to merge broken character segments
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Convert into binary
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Remove the plate border
    h, w = binary.shape
    margin = int(h * 0.12)
    binary[0:margin, :] = 0
    binary[h - margin : h, :] = 0

    return binary, ratio


def segment_characters(
    plate_image: np.ndarray,
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    Segment individual characters from license plate using OpenCV

    Args:
        plate_image: BGR image from OpenCV

    Returns:
        List of (character_image, bbox) tuples sorted left to right
    """
    original_h, original_w = plate_image.shape[:2]
    binary, ratio = preprocess_plate_for_segmentation(plate_image)

    # Find all potential characters
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_h, img_w = binary.shape[:2]
    candidates = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / float(h)

        # Filter to catch blurry characters
        if h > (img_h * 0.2) and w < (img_w * 0.4) and aspect_ratio < 1.2:
            candidates.append((x, y, w, h))

    if not candidates:
        return []

    # Find the median from each character
    heights = [c[3] for c in candidates]
    median_h = np.median(heights)

    # 3. Filter by Height and Vertical alignment
    y_centers = [c[1] + (c[3] / 2) for c in candidates]
    median_y_center = np.median(y_centers)

    filtered = []
    for c in candidates:
        x, y, w, h = c
        center_y = y + (h / 2)

        if abs(h - median_h) < (median_h * 0.45) and abs(center_y - median_y_center) < (
            img_h * 0.15
        ):
            filtered.append(c)

    # Sort from left to right
    filtered.sort(key=lambda x: x[0])

    # Prevent characters to be detected multiple times
    final_chars = []
    for i in range(len(filtered)):
        if i == 0:
            final_chars.append(filtered[i])
        else:
            prev_x = final_chars[-1][0]
            curr_x = filtered[i][0]
            if curr_x - prev_x > 5:
                final_chars.append(filtered[i])

    results = []
    for x, y, w, h in final_chars:
        # Return back to original size
        nx, ny, nw, nh = int(x / ratio), int(y / ratio), int(w / ratio), int(h / ratio)

        # Keep identified characters centered by adding padding
        p = 3
        x1, y1 = max(0, nx - p), max(0, ny - p)
        x2, y2 = min(original_w, nx + nw + p), min(original_h, ny + nh + p)

        char_crop = plate_image[y1:y2, x1:x2]
        if char_crop.size > 0:
            results.append((char_crop, (nx, ny, nw, nh)))

    return results


def recognize_character(char_image: np.ndarray, model) -> Tuple[str, float]:
    """
    Recognize a single character using VGG19 Keras model

    Args:
        char_image: BGR image of character from OpenCV
        model: VGG19 character recognition Keras model
        device: Device parameter (for compatibility, not used with Keras)

    Returns:
        (predicted_character, confidence)
    """
    try:
        # Validate input
        if char_image is None or char_image.size == 0:
            logger.warning("Empty character image received")
            return "?", 0.0

        # Convert BGR to RGB
        char_image_rgb = cv2.cvtColor(char_image, cv2.COLOR_BGR2RGB)

        # Resize to model input size (96x96 for VGG19)
        char_image_resized = cv2.resize(char_image_rgb, (96, 96))

        # Normalize to [0, 1]
        char_image_normalized = char_image_resized.astype("float32") / 255.0

        # Add batch dimension: (96, 96, 3) -> (1, 96, 96, 3)
        input_data = np.expand_dims(char_image_normalized, axis=0)

        # Inference using Keras model
        predictions = model.predict(input_data, verbose=0)

        # Get the predicted class and confidence
        predicted_idx = int(np.argmax(predictions[0]))
        confidence_val = float(np.max(predictions[0]))

        # Map index to character (0-9, A-Z)
        predicted_char = IDX_TO_CHAR.get(predicted_idx, "?")

        logger.debug(f"Character recognition: {predicted_char} ({confidence_val:.4f})")

        return predicted_char, confidence_val

    except Exception as e:
        logger.error(f"Error recognizing character: {str(e)}")
        return "?", 0.0
