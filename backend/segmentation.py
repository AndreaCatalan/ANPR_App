import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# DARK/LOW-LIGHT CONDITION HANDLING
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
        table = np.array(
            [((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]
        ).astype(np.uint8)
        plate_image = cv2.LUT(plate_image, table)
        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        logger.info(f"After initial boost: brightness={mean_brightness:.1f}")

    gamma = 4.0 if mean_brightness < 50 else (3.0 if mean_brightness < 80 else 2.0)
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]).astype(
        np.uint8
    )
    plate_image = cv2.LUT(plate_image, table)

    lab = cv2.cvtColor(plate_image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    l = clahe.apply(l)
    plate_image = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    plate_image = cv2.normalize(plate_image, None, 0, 255, cv2.NORM_MINMAX)
    return plate_image


# ANGLED VIEW / PERSPECTIVE CORRECTION
def deskew_plate(plate_image: np.ndarray) -> np.ndarray:
    """Correct plate angle using Hough line detection."""
    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10
    )
    if lines is not None:
        angles = [
            np.arctan2(l[0][3] - l[0][1], l[0][2] - l[0][0]) * 180 / np.pi
            for l in lines
        ]
        valid = [a for a in angles if abs(a) < 45]
        if valid:
            angle = np.median(valid)
            h, w = plate_image.shape[:2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
            return cv2.warpAffine(
                plate_image,
                M,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
    return plate_image


# MULTI-STRATEGY BINARIZATION
def get_best_binary(gray: np.ndarray) -> np.ndarray:
    """Try multiple binarization strategies, return the one with most valid contours."""
    h, w = gray.shape
    candidates = []

    # Strategy 1: Otsu on blurred
    b1 = cv2.threshold(
        cv2.GaussianBlur(gray, (5, 5), 0),
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )[1]
    candidates.append(b1)

    # Strategy 2: CLAHE + Otsu
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    b2 = cv2.threshold(
        cv2.GaussianBlur(clahe.apply(gray), (5, 5), 0),
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )[1]
    candidates.append(b2)

    # Strategy 3: Adaptive Gaussian
    b3 = cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray, (5, 5), 0),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        4,
    )
    candidates.append(b3)

    # Strategy 4: Equalized + Otsu
    b4 = cv2.threshold(
        cv2.GaussianBlur(cv2.equalizeHist(gray), (5, 5), 0),
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )[1]
    candidates.append(b4)

    # Strategy 5 (NEW): Morphological opening after Otsu to separate touching/bleeding chars.
    # Targets blurry/low-contrast plates where ink bleeds into neighbors (e.g. C→P, B+G merge).
    # A small vertical-kernel open breaks horizontal ink bridges between close characters
    # without destroying the vertical stroke body of each character.
    raw_otsu = cv2.threshold(
        cv2.GaussianBlur(gray, (3, 3), 0),
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )[1]
    sep_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, 3)
    )  # vertical only — preserves char width
    b5 = cv2.morphologyEx(raw_otsu, cv2.MORPH_OPEN, sep_kernel)
    candidates.append(b5)

    margin = int(h * 0.12)
    for b in candidates:
        b[0:margin, :] = 0
        b[h - margin : h, :] = 0

    def score(binary):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        count = 0
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            ar = cw / float(ch) if ch > 0 else 0
            if (
                h * 0.20 < ch < h * 0.90
                and w * 0.01 < cw < w * 0.30
                and 0.05 < ar < 1.5
            ):
                count += 1
        return count

    best = max(candidates, key=score)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(best, cv2.MORPH_CLOSE, kernel)


# CHARACTER CONTOUR EXTRACTION
def extract_char_contours(
    binary: np.ndarray,
    plate_image: np.ndarray,
    min_h=0.20,
    max_h=0.90,
    min_w=0.01,
    max_w=0.30,
    min_ar=0.05,
    max_ar=1.5,
    h_diff=0.50,
    y_diff=0.20,
):
    """Extract and filter character contours from binary image."""
    img_h, img_w = binary.shape[:2]
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        ar = w / float(h) if h > 0 else 0
        if (
            img_h * min_h < h < img_h * max_h
            and img_w * min_w < w < img_w * max_w
            and min_ar < ar < max_ar
        ):
            candidates.append((x, y, w, h))

    if not candidates:
        return []

    heights = [c[3] for c in candidates]
    med_h = np.median(heights)
    y_centers = [c[1] + c[3] / 2 for c in candidates]
    med_y = np.median(y_centers)

    filtered = [
        (x, y, w, h)
        for x, y, w, h in candidates
        if abs(h - med_h) < med_h * h_diff and abs((y + h / 2) - med_y) < img_h * y_diff
    ]
    filtered.sort(key=lambda c: c[0])

    # Estimate typical character width for smarter adaptive thresholds.
    # Using median width instead of a fixed fraction of plate width makes
    # the gap and merge logic scale correctly regardless of how many
    # characters are on the plate or how zoomed-in the crop is.
    widths = [c[2] for c in filtered]
    med_w = np.median(widths) if widths else img_w * 0.08

    result = []
    for c in filtered:
        if not result:
            result.append(list(c))
        else:
            prev = result[-1]
            overlap = (prev[0] + prev[2]) - c[0]
            smaller_w = min(prev[2], c[2])

            # FIX 1: Tighten overlap merge threshold from 0.60 → 0.75.
            # The original 0.60 was too permissive: closely spaced characters
            # like "B" and "G" were being merged into a single wide contour,
            # causing one character to silently disappear.
            # At 0.75 we only merge genuine duplicate/split contours of the
            # same character (true overlap > 75%), not merely adjacent chars.
            if overlap > smaller_w * 0.75:
                nx = min(prev[0], c[0])
                nw = max(prev[0] + prev[2], c[0] + c[2]) - nx
                result[-1] = [nx, prev[1], nw, max(prev[3], c[3])]

            # FIX 2: Replace the plate-width-relative gap threshold with a
            # median-char-width-relative one.
            # Old: img_w * 0.40  ← nearly half the plate, swallowed the
            #      CBG → 1042 separator gap and merged the two groups.
            # New: med_w * 1.8   ← 1.8× the typical char width comfortably
            #      covers normal inter-character spacing (and even the
            #      separator hyphen space) without bridging across the
            #      larger group-to-group gap on PH-format plates.
            elif c[0] - (prev[0] + prev[2]) < med_w * 1.8:
                result.append(list(c))
            else:
                # Gap is larger than 1.8 char widths — still keep the
                # character rather than silently dropping it.
                result.append(list(c))

    chars = []
    ph, pw = plate_image.shape[:2]
    for x, y, w, h in result:
        pad = 3
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(pw, x + w + pad)
        y2 = min(ph, y + h + pad)
        img = plate_image[y1:y2, x1:x2]
        if img.size > 0:
            chars.append((img, (x, y, w, h)))
    return chars


# MAIN SEGMENTATION PIPELINE
def segment_characters(
    plate_image: np.ndarray,
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Multi-strategy character segmentation with automatic fallbacks."""
    plate_image = enhance_dark_plate(plate_image)
    plate_image = deskew_plate(plate_image)

    h, w = plate_image.shape[:2]
    if w < 300:
        scale = min(300 / w, 1024 / h)
        plate_image = cv2.resize(
            plate_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC
        )

    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    binary = get_best_binary(gray)

    param_sets = [
        dict(
            min_h=0.20,
            max_h=0.90,
            min_w=0.01,
            max_w=0.30,
            min_ar=0.05,
            max_ar=1.5,
            h_diff=0.45,
            y_diff=0.15,
        ),
        dict(
            min_h=0.15,
            max_h=0.92,
            min_w=0.008,
            max_w=0.35,
            min_ar=0.04,
            max_ar=1.8,
            h_diff=0.55,
            y_diff=0.20,
        ),
        dict(
            min_h=0.10,
            max_h=0.95,
            min_w=0.005,
            max_w=0.40,
            min_ar=0.03,
            max_ar=2.0,
            h_diff=0.70,
            y_diff=0.30,
        ),
    ]

    for i, params in enumerate(param_sets):
        result = extract_char_contours(binary, plate_image, **params)
        if len(result) >= 4:
            logger.info(f"Contour segmentation (pass {i + 1}): {len(result)} chars")
            return result
        logger.info(f"Pass {i + 1}: {len(result)} chars, trying looser params...")

    logger.info("Contour segmentation failed — returning best attempt")
    result = extract_char_contours(
        binary,
        plate_image,
        min_h=0.08,
        max_h=0.95,
        min_w=0.004,
        max_w=0.45,
        min_ar=0.02,
        max_ar=2.5,
        h_diff=0.80,
        y_diff=0.40,
    )
    return result
