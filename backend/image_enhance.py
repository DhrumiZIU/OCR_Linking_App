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
    """Rotate image without clipping corners, using white/light paper padding."""
    if abs(angle_deg) < 0.6:
        return img
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    bg_val = (250, 250, 250) if img.ndim == 3 else 250
    return cv2.warpAffine(
        img,
        mat,
        (w, h),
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


def enhance_handwriting_for_ocr(img_bgr: np.ndarray, quality: ImageQuality) -> np.ndarray:
    """
    Gentle handwriting & notebook lighting normalization:
    upscales small photos, deskews, and removes uneven paper shadows
    without distorting thin cursive stroke gaps.
    """
    work = img_bgr.copy()
    h, w = work.shape[:2]

    if w < 1800:
        scale = min(2.0, 2000.0 / max(1, w))
        work = cv2.resize(work, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if abs(quality.skew_angle) >= 0.8:
        work = rotate_bound(work, quality.skew_angle)

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    k_size = max(41, (min(work.shape[:2]) // 14) | 1)
    bg = cv2.GaussianBlur(l_ch, (k_size, k_size), 0)
    bg_safe = np.maximum(bg.astype(np.float32), 15.0)
    l_norm = np.clip((l_ch.astype(np.float32) / bg_safe) * 242.0, 0, 255).astype(np.uint8)

    # Sharpen strokes proportional to blur severity
    if quality.blur_score < 60.0:
        bl = cv2.GaussianBlur(l_norm, (0, 0), sigmaX=1.2)
        l_norm = cv2.addWeighted(l_norm, 1.6, bl, -0.6, 0)
    elif quality.blur_score < 130.0:
        bl = cv2.GaussianBlur(l_norm, (0, 0), sigmaX=1.0)
        l_norm = cv2.addWeighted(l_norm, 1.4, bl, -0.4, 0)

    # Light CLAHE to lift faint pencil/ink marks
    clip_limit = 2.5 if quality.contrast_score < 50.0 else 1.6
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_norm)

    merged_lab = cv2.merge([l_norm, a_ch, b_ch])
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
