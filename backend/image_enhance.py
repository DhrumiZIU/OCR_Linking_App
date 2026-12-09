from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

# Allow large high-DPI scanned pages without triggering Pillow DecompressionBombError
Image.MAX_IMAGE_PIXELS = None


@dataclass
class ImageQuality:
    blur_score: float
    contrast_score: float
    skew_angle: float
    width: int
    height: int

    @property
    def is_blurry(self) -> bool:
        return self.blur_score < 110.0

    @property
    def is_low_contrast(self) -> bool:
        return self.contrast_score < 32.0


def load_upright_bgr(image_path: Path) -> Tuple[np.ndarray, bool]:
    """Load an image applying EXIF orientation so pixel coordinates match visual upright display."""
    with Image.open(image_path) as pil_img:
        transposed = ImageOps.exif_transpose(pil_img)
        exif_changed = transposed is not pil_img
        rgb = transposed.convert("RGB")
        arr = np.array(rgb)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return bgr, exif_changed


def save_bgr(image_bgr: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate document skew angle within +/- 12 degrees using edge foreground geometry."""
    h, w = gray.shape
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(gray, (0, 0), fx=scale, fy=scale) if scale < 1.0 else gray

    # Emphasize horizontal text lines via morphological close
    inv = cv2.bitwise_not(small)
    thresh = cv2.adaptiveThreshold(
        inv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, -8
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 2))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    coords = np.column_stack(np.where(dilated > 0))
    if len(coords) < 120:
        return 0.0

    # cv2.minAreaRect takes (x, y)
    pts = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    angle = float(rect[-1])
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    if abs(angle) > 12.0 or abs(angle) < 0.6:
        return 0.0
    return round(angle, 2)


def measure_image_quality(img_bgr: np.ndarray) -> ImageQuality:
    """Compute blur score (Laplacian variance), contrast spread, and skew angle."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Normalize size for resolution-invariant blur scoring (~1200px wide)
    target_w = 1200.0
    if w > 0 and abs(w - target_w) > 150:
        scale = target_w / float(w)
        norm_gray = cv2.resize(gray, (int(w * scale), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        norm_gray = gray

    lap = cv2.Laplacian(norm_gray, cv2.CV_64F)
    blur_score = float(lap.var())

    p5, p95 = np.percentile(norm_gray, [5, 95])
    contrast_score = float(p95 - p5)

    skew_angle = estimate_skew_angle(gray)
    return ImageQuality(
        blur_score=round(blur_score, 2),
        contrast_score=round(contrast_score, 2),
        skew_angle=skew_angle,
        width=w,
        height=h,
    )


def rotate_bound(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image without clipping corners — expands canvas to fit rotated content."""
    if abs(angle_deg) < 0.6:
        return img
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

    # Compute new bounding box that contains the full rotated image
    import math
    rad = math.radians(abs(angle_deg))
    new_w = int(math.ceil(w * math.cos(rad) + h * math.sin(rad)))
    new_h = int(math.ceil(h * math.cos(rad) + w * math.sin(rad)))

    # Shift the rotation matrix to translate the image center to the new canvas center
    mat[0, 2] += (new_w / 2.0) - cx
    mat[1, 2] += (new_h / 2.0) - cy

    bg_val = (250, 250, 250) if img.ndim == 3 else 250
    return cv2.warpAffine(
        img,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_val,
    )


def rotate_right_angle(img: np.ndarray, angle_deg: int) -> np.ndarray:
    """Rotate image clockwise by 90, 180, or 270 degrees cleanly."""
    norm = int(angle_deg) % 360
    if norm == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if norm == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if norm == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _binarize_for_ocr(gray: np.ndarray) -> np.ndarray:
    """
    Clean black-on-white binarized image for extremely low-contrast or heavily
    noise-blurred pages where grayscale tricks fall short.
    """
    denoised = cv2.fastNlMeansDenoising(gray, h=12, templateWindowSize=7, searchWindowSize=21)
    blurred = cv2.GaussianBlur(denoised, (3, 3), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
    white_otsu = int(np.sum(otsu == 255))
    white_adapt = int(np.sum(adapt == 255))
    best_bin = otsu if white_otsu >= white_adapt else adapt
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
    return cv2.morphologyEx(best_bin, cv2.MORPH_CLOSE, kernel, iterations=1)


def enhance_for_ocr(img_bgr: np.ndarray, quality: ImageQuality) -> np.ndarray:
    """
    Enhance blurry, faded, shadowed, skewed, or handwritten scans while preserving
    stroke continuity (avoiding destructive hard binarization).
    """
    work = img_bgr.copy()
    h, w = work.shape[:2]

    # 1. Upscale low-resolution photos/crops so handwriting loops have crisp pixel support
    if w < 1800:
        scale = min(2.5, 2000.0 / max(1, w))
        work = cv2.resize(work, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # 2. Deskew tilted scans/camera shots
    if abs(quality.skew_angle) >= 0.8:
        work = rotate_bound(work, quality.skew_angle)

    # 3. Illumination / shadow normalization in LAB lightness channel
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Wider kernel for large page shadows
    k_size = max(41, (min(work.shape[:2]) // 14) | 1)
    bg = cv2.GaussianBlur(l_ch, (k_size, k_size), 0)
    bg_safe = np.maximum(bg.astype(np.float32), 15.0)
    l_norm = np.clip((l_ch.astype(np.float32) / bg_safe) * 240.0, 0, 255).astype(np.uint8)

    # 4. Edge-preserving denoise with noise-adaptive parameters
    noise_sigma = 32 if quality.blur_score < 50.0 else 22
    denoised = cv2.bilateralFilter(l_norm, d=7, sigmaColor=noise_sigma, sigmaSpace=noise_sigma)

    # 5. Local CLAHE contrast boost for faint ink / pencil / faded thermal receipts
    if quality.contrast_score < 30.0:
        clip_limit, tile = 3.5, (6, 6)
    elif quality.contrast_score < 55.0:
        clip_limit, tile = 2.8, (8, 8)
    else:
        clip_limit, tile = 2.0, (10, 10)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    contrasted = clahe.apply(denoised)

    # 6. Adaptive unsharp masking — stronger when Laplacian variance is very low
    if quality.blur_score < 30.0:
        sigma, amount = 2.0, 2.4
    elif quality.blur_score < 60.0:
        sigma, amount = 1.7, 2.0
    elif quality.blur_score < 120.0:
        sigma, amount = 1.3, 1.6
    else:
        sigma, amount = 1.0, 1.2

    blurred_g = cv2.GaussianBlur(contrasted, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(contrasted, 1.0 + amount, blurred_g, -amount, 0)

    # 7. Blend a binarized layer for extreme blur/contrast cases to get crisper edges
    if quality.blur_score < 40.0 or quality.contrast_score < 25.0:
        gray_work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        bin_layer = _binarize_for_ocr(gray_work)
        sharpened = cv2.addWeighted(sharpened, 0.6, bin_layer, 0.4, 0)

    merged_lab = cv2.merge([sharpened, a_ch, b_ch])
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def _remove_ruled_lines(gray: np.ndarray) -> np.ndarray:
    """
    Detect and remove horizontal ruled lines from notebook/form paper
    so OCR doesn't confuse them with text strokes.
    """
    h, w = gray.shape
    # Morphological open with a very wide horizontal kernel to isolate ruled lines
    kw = max(60, w // 8)
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
    lines_mask = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_h, iterations=1)
    # Suppress detected line pixels by lifting them back to background (white)
    # Only suppress if the line pixels are darker than 190 (actual ink lines, not shadow edges)
    suppress = (lines_mask < 190).astype(np.uint8) * 255
    result = gray.copy()
    result[suppress > 0] = 240
    return result


def _isolate_ink_channel(img_bgr: np.ndarray) -> np.ndarray:
    """
    Produce a grayscale image with maximally dark ink on white background.
    Boosts both black ink (all channels dark) and blue ballpoint
    (R and G low, B relatively lower than white paper) while keeping
    white paper white — preserving or improving overall contrast.
    """
    b, g, r = cv2.split(img_bgr.astype(np.float32))

    # Standard perceptual luminance — dark ink on white (baseline)
    gray_std = 0.299 * r + 0.587 * g + 0.114 * b

    # Blue ink enhancement: when B > avg(R,G), the pixel has a blue tint.
    # Subtracting the blue excess makes blue-tinted ink appear darker.
    avg_rg = (r + g) / 2.0
    blue_tint = np.maximum(0.0, b - avg_rg)          # positive for blue-tinted pixels
    ink = np.clip(gray_std - blue_tint * 0.4, 0, 255).astype(np.uint8)
    return ink


def enhance_handwriting_for_ocr(img_bgr: np.ndarray, quality: ImageQuality) -> np.ndarray:
    """
    Aggressive handwriting enhancement pipeline:
    - Large upscale to give OCR enough pixel detail on cursive strokes
    - Blue/black ink isolation so colored paper doesn't dilute ink contrast
    - Ruled-line removal for notebook/form pages
    - Strong shadow normalization + CLAHE + sharpening
    """
    work = img_bgr.copy()
    h, w = work.shape[:2]

    # Upscale aggressively — handwriting needs 2400+ px width for reliable OCR
    target_w = 2600
    if w < target_w:
        scale = min(3.0, target_w / max(1, w))
        work = cv2.resize(work, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if abs(quality.skew_angle) >= 0.6:
        work = rotate_bound(work, quality.skew_angle)

    # Ink channel isolation (helps both blue ballpoint and black ink on colored/ruled paper)
    ink_gray = _isolate_ink_channel(work)
    gray_work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    # Blend ink-isolated channel with plain grayscale for robustness
    gray_blend = cv2.addWeighted(gray_work, 0.45, ink_gray, 0.55, 0)

    # Remove ruled lines before shadow normalization
    gray_no_lines = _remove_ruled_lines(gray_blend)

    # Shadow normalization: divide by smoothed background estimate
    k_size = max(51, (min(work.shape[:2]) // 10) | 1)
    bg = cv2.GaussianBlur(gray_no_lines, (k_size, k_size), 0)
    bg_safe = np.maximum(bg.astype(np.float32), 10.0)
    l_norm = np.clip((gray_no_lines.astype(np.float32) / bg_safe) * 245.0, 0, 255).astype(np.uint8)

    # CLAHE — tile size tuned for handwriting character density
    clip_limit = 3.5 if quality.contrast_score < 45.0 else 2.5
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(6, 6))
    l_norm = clahe.apply(l_norm)

    # Strong unsharp mask — handwriting strokes need crisp edges
    if quality.blur_score < 50.0:
        sigma, amount = 1.8, 2.8
    elif quality.blur_score < 110.0:
        sigma, amount = 1.4, 2.2
    else:
        sigma, amount = 1.1, 1.8
    blurred_g = cv2.GaussianBlur(l_norm, (0, 0), sigmaX=sigma)
    sharpened = np.clip(
        l_norm.astype(np.float32) * (1.0 + amount) - blurred_g.astype(np.float32) * amount,
        0, 255
    ).astype(np.uint8)

    # For very low contrast, blend in a binarized layer to get hard edges
    if quality.contrast_score < 35.0 or quality.blur_score < 45.0:
        denoised = cv2.fastNlMeansDenoising(sharpened, h=10)
        _, bin_layer = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        sharpened = cv2.addWeighted(sharpened, 0.55, bin_layer, 0.45, 0)

    # Pad all edges so text at the very bottom/top/sides isn't clipped by OCR engine
    pad = max(24, sharpened.shape[0] // 40)
    sharpened = cv2.copyMakeBorder(sharpened, pad, pad, pad, pad,
                                   cv2.BORDER_CONSTANT, value=250)

    # Return as BGR (Vision OCR handles grayscale PNG fine)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)


def enhance_handwriting_binarized(img_bgr: np.ndarray, quality: ImageQuality) -> np.ndarray:
    """
    Pure binarization pipeline variant for handwriting — produces a clean black-on-white
    image. Used as a second OCR pass variant to compare against the enhanced grayscale pass.
    """
    work = img_bgr.copy()
    h, w = work.shape[:2]

    target_w = 2400
    if w < target_w:
        scale = min(3.0, target_w / max(1, w))
        work = cv2.resize(work, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if abs(quality.skew_angle) >= 0.6:
        work = rotate_bound(work, quality.skew_angle)

    ink_gray = _isolate_ink_channel(work)
    gray_work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    gray_blend = cv2.addWeighted(gray_work, 0.4, ink_gray, 0.6, 0)
    gray_no_lines = _remove_ruled_lines(gray_blend)

    # Denoise before binarization
    denoised = cv2.fastNlMeansDenoising(gray_no_lines, h=14, templateWindowSize=7, searchWindowSize=21)

    # Otsu global threshold
    _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Adaptive threshold (handles uneven lighting better)
    adapt = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 29, 11
    )

    # Pick whichever has more white (less ink noise, cleaner background)
    best = otsu if np.sum(otsu == 255) >= np.sum(adapt == 255) else adapt

    # Light morphological close to reconnect broken strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
    cleaned = cv2.morphologyEx(best, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Pad edges so bottom/top lines aren't cut during OCR
    pad = max(24, cleaned.shape[0] // 40)
    cleaned = cv2.copyMakeBorder(cleaned, pad, pad, pad, pad,
                                 cv2.BORDER_CONSTANT, value=255)

    return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)
