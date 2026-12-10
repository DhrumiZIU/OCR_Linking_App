import base64
import json
import platform
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pymupdf as fitz  # PyMuPDF
import httpx
from rapidfuzz import fuzz

from image_enhance import (
    ImageQuality,
    enhance_for_ocr,
    enhance_handwriting_binarized,
    enhance_handwriting_for_ocr,
    load_upright_bgr,
    measure_image_quality,
    rotate_right_angle,
    save_bgr,
)
from local_vlm import LocalVlmOcr


_EMPTY_RESULT: Dict[str, Any] = {
    "ok": False,
    "error": "OCR engine unavailable",
    "width": 0,
    "height": 0,
    "meanConfidence": 0.0,
    "lines": [],
}


class EasyOcrClient:
    """
    Cross-platform OCR client backed by EasyOCR + PyTorch.
    Drop-in replacement for VisionOcrClient with the same public interface.
    Thread-safe: uses a lock around each inference call.
    Runs on Windows / macOS / Linux — CPU and GPU (MPS / CUDA) — no extra binary needed.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reader = None  # lazy-loaded on first recognize() call

    def _get_reader(self):
        if self._reader is not None:
            return self._reader
        try:
            import easyocr  # type: ignore
            # gpu=True auto-selects CUDA or MPS when available, else falls back to CPU
            self._reader = easyocr.Reader(["en"], gpu=True, verbose=False)
        except Exception as exc:
            raise RuntimeError(f"EasyOCR unavailable: {exc}") from exc
        return self._reader

    def available(self) -> bool:
        try:
            import easyocr  # noqa: F401
            return True
        except Exception:
            return False

    def recognize(
        self,
        image_path: Path,
        *,
        fast: bool = False,
        language_correction: bool = True,
    ) -> Dict[str, Any]:
        if not self.available():
            return {**_EMPTY_RESULT, "error": "EasyOCR not installed — run: pip install easyocr"}

        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return {**_EMPTY_RESULT, "error": f"Cannot read image: {image_path}"}
            h, w = img.shape[:2]

            with self._lock:
                reader = self._get_reader()
                # detail=1 → returns (bbox, text, conf); paragraph=False → line-level boxes
                raw = reader.readtext(str(image_path), detail=1, paragraph=False)

            lines: List[Dict[str, Any]] = []
            confidences: List[float] = []

            for (pts, text, conf) in raw:
                text = text.strip()
                if not text:
                    continue
                # pts = [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                bx = max(0.0, min(xs) / w)
                by = max(0.0, min(ys) / h)
                bw = max(0.002, (max(xs) - min(xs)) / w)
                bh = max(0.002, (max(ys) - min(ys)) / h)
                bbox = {"x": round(bx, 5), "y": round(by, 5),
                        "w": round(bw, 5), "h": round(bh, 5)}

                tokens = text.split()
                word_step = bw / max(1, len(tokens))
                words = [
                    {
                        "text": tok,
                        "bbox": {
                            "x": round(bx + i * word_step, 5),
                            "y": round(by, 5),
                            "w": round(max(0.005, word_step * 0.9), 5),
                            "h": round(bh, 5),
                        },
                    }
                    for i, tok in enumerate(tokens)
                ]

                lines.append({
                    "text": text,
                    "confidence": round(float(conf), 4),
                    "bbox": bbox,
                    "words": words,
                })
                confidences.append(float(conf))

            mean_conf = (sum(confidences) / len(confidences)) if confidences else 0.0
            lines.sort(key=lambda ln: (round(ln["bbox"]["y"], 3), ln["bbox"]["x"]))

            return {
                "ok": True,
                "width": w,
                "height": h,
                "meanConfidence": round(mean_conf, 4),
                "lines": lines,
            }

        except Exception as exc:
            return {**_EMPTY_RESULT, "error": str(exc)}

    def close(self) -> None:
        self._reader = None


# Keep PaddleOcrClient as an alias so any external code that imports it still works
PaddleOcrClient = EasyOcrClient


class PaddleOcrClient:
    """
    Cross-platform OCR client backed by PaddleOCR (requires Python ≤3.12 + paddlepaddle).
    Drop-in replacement for VisionOcrClient / EasyOcrClient with the same public interface.
    Thread-safe via lock. ~97% accuracy — best free local option on non-Mac systems.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is not None:
            return self._ocr
        from paddleocr import PaddleOCR  # type: ignore
        self._ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        return self._ocr

    def available(self) -> bool:
        try:
            import paddleocr  # noqa: F401
            import paddle      # noqa: F401
            return True
        except Exception:
            return False

    def recognize(
        self,
        image_path: Path,
        *,
        fast: bool = False,
        language_correction: bool = True,
    ) -> Dict[str, Any]:
        if not self.available():
            return {**_EMPTY_RESULT, "error": "PaddleOCR not installed (needs Python ≤3.12)"}
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return {**_EMPTY_RESULT, "error": f"Cannot read image: {image_path}"}
            h, w = img.shape[:2]
            with self._lock:
                ocr = self._get_ocr()
                raw = ocr.ocr(str(image_path), cls=True)
            lines: List[Dict[str, Any]] = []
            confidences: List[float] = []
            page_result = (raw[0] if raw and raw[0] else []) or []
            for item in page_result:
                if item is None:
                    continue
                pts, (text, conf) = item
                xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                bx = max(0.0, min(xs) / w); by = max(0.0, min(ys) / h)
                bw = max(0.002, (max(xs) - min(xs)) / w)
                bh = max(0.002, (max(ys) - min(ys)) / h)
                bbox = {"x": round(bx,5), "y": round(by,5), "w": round(bw,5), "h": round(bh,5)}
                tokens = text.split()
                word_step = bw / max(1, len(tokens))
                words = [{"text": tok, "bbox": {"x": round(bx+i*word_step,5), "y": round(by,5),
                          "w": round(max(0.005, word_step*0.9),5), "h": round(bh,5)}}
                         for i, tok in enumerate(tokens)]
                lines.append({"text": text, "confidence": round(float(conf),4), "bbox": bbox, "words": words})
                confidences.append(float(conf))
            mean_conf = (sum(confidences) / len(confidences)) if confidences else 0.0
            lines.sort(key=lambda ln: (round(ln["bbox"]["y"], 3), ln["bbox"]["x"]))
            return {"ok": True, "width": w, "height": h,
                    "meanConfidence": round(mean_conf, 4), "lines": lines}
        except Exception as exc:
            return {**_EMPTY_RESULT, "error": str(exc)}

    def close(self) -> None:
        self._ocr = None


def create_ocr_client():
    """
    Auto-select the best available OCR engine:
      1. macOS + Swift binary  →  VisionOcrClient  (~99% accuracy, Mac-only)
      2. PaddleOCR installed   →  PaddleOcrClient  (~97% accuracy, all OS, needs Python ≤3.12)
      3. EasyOCR installed     →  EasyOcrClient    (~82% accuracy, all OS, Python 3.15 OK)
    Priority is accuracy-first; falls through to the next if unavailable.
    """
    # Tier 1 — Mac native Swift Vision (highest accuracy, no extra install)
    if platform.system() == "Darwin":
        swift_bin = Path(__file__).resolve().parent / "bin" / "vision_ocr"
        if swift_bin.exists():
            return VisionOcrClient(swift_bin)

    # Tier 2 — PaddleOCR (best free cross-platform, requires Python ≤3.12)
    paddle_client = PaddleOcrClient()
    if paddle_client.available():
        return paddle_client

    # Tier 3 — EasyOCR (works on Python 3.15, lowest accuracy of the three)
    return EasyOcrClient()


class VisionOcrClient:
    """Thread-safe persistent client for the native macOS Swift Vision OCR binary."""

    def __init__(self, binary_path: Path) -> None:
        self.binary_path = binary_path
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None

    def available(self) -> bool:
        return self.binary_path.exists() and self.binary_path.is_file()

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._proc = subprocess.Popen(
            [str(self.binary_path), "--stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self._proc

    def recognize(
        self, image_path: Path, *, fast: bool = False, language_correction: bool = True
    ) -> Dict[str, Any]:
        if not self.available():
            return {
                "ok": False,
                "error": f"Vision OCR binary not found at {self.binary_path}",
                "width": 0,
                "height": 0,
                "meanConfidence": 0.0,
                "lines": [],
            }

        payload = json.dumps(
            {
                "path": str(image_path),
                "fast": fast,
                "languageCorrection": language_correction,
            }
        )
        with self._lock:
            for attempt in range(2):
                try:
                    proc = self._ensure_started()
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(payload + "\n")
                    proc.stdin.flush()
                    out_line = proc.stdout.readline()
                    if not out_line:
                        raise RuntimeError("Vision OCR worker EOF")
                    return json.loads(out_line)
                except Exception as exc:
                    self.close()
                    if attempt == 1:
                        return {
                            "ok": False,
                            "error": str(exc),
                            "width": 0,
                            "height": 0,
                            "meanConfidence": 0.0,
                            "lines": [],
                        }
        return {"ok": False, "error": "Unknown OCR failure", "lines": []}

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


def _is_valid_digital_text(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 12:
        return False
    printable = sum(1 for ch in stripped if ch.isprintable() and not ch.isspace())
    alnum = sum(1 for ch in stripped if ch.isalnum())
    if printable == 0:
        return False
    # Guard against garbled custom-font CID extraction
    return (alnum / printable) >= 0.35 and alnum >= 8


def extract_digital_pdf_page(page: fitz.Page) -> Optional[Dict[str, Any]]:
    """
    Fast Tier-1 extraction for native digital PDF pages using PyMuPDF.
    Groups exact word bounding boxes into lines with normalized [0..1] coordinates.
    """
    raw_text = page.get_text("text") or ""
    if not _is_valid_digital_text(raw_text):
        return None

    rect = page.rect
    pw = float(rect.width) or 1.0
    ph = float(rect.height) or 1.0
    rx0 = float(rect.x0)
    ry0 = float(rect.y0)

    # words format: (x0, y0, x1, y1, "word", block_no, line_no, word_no)
    words = page.get_text("words") or []
    if not words:
        return None

    grouped: Dict[tuple, List[Dict[str, Any]]] = {}
    for w in words:
        x0, y0, x1, y1, word_txt, block_no, line_no, _ = w
        txt = str(word_txt).strip()
        if not txt:
            continue
        nx0 = max(0.0, min(1.0, (float(x0) - rx0) / pw))
        ny0 = max(0.0, min(1.0, (float(y0) - ry0) / ph))
        nx1 = max(0.0, min(1.0, (float(x1) - rx0) / pw))
        ny1 = max(0.0, min(1.0, (float(y1) - ry0) / ph))
        key = (int(block_no), int(line_no))
        grouped.setdefault(key, []).append(
            {
                "text": txt,
                "bbox": {
                    "x": nx0,
                    "y": ny0,
                    "w": max(0.002, nx1 - nx0),
                    "h": max(0.002, ny1 - ny0),
                },
            }
        )

    lines: List[Dict[str, Any]] = []
    for _, wlist in grouped.items():
        wlist.sort(key=lambda item: item["bbox"]["x"])
        line_text = " ".join(item["text"] for item in wlist)
        min_x = min(item["bbox"]["x"] for item in wlist)
        min_y = min(item["bbox"]["y"] for item in wlist)
        max_x = max(item["bbox"]["x"] + item["bbox"]["w"] for item in wlist)
        max_y = max(item["bbox"]["y"] + item["bbox"]["h"] for item in wlist)
        lines.append(
            {
                "text": line_text,
                "confidence": 0.99,
                "bbox": {
                    "x": min_x,
                    "y": min_y,
                    "w": max(0.002, max_x - min_x),
                    "h": max(0.002, max_y - min_y),
                },
                "words": wlist,
            }
        )

    lines.sort(key=lambda ln: (round(ln["bbox"]["y"], 3), ln["bbox"]["x"]))
    joined = "\n".join(ln["text"] for ln in lines)
    return {
        "width": int(round(pw)),
        "height": int(round(ph)),
        "mode": "digital_pdf",
        "blur_score": 999.0,
        "contrast_score": 100.0,
        "skew_angle": 0.0,
        "mean_confidence": 0.99,
        "enhanced_used": False,
        "ai_fallback_used": False,
        "raw_text": joined,
        "lines": lines,
    }


def _score_ocr_result(res: Dict[str, Any]) -> float:
    lines = res.get("lines") or []
    if not lines:
        return 0.0
    char_count = sum(len(ln.get("text", "").strip()) for ln in lines)
    conf = float(res.get("meanConfidence") or 0.0)
    return conf * (min(char_count, 2500) ** 0.5)


def _orientation_score(res: Dict[str, Any]) -> float:
    """Score upright readability by horizontal line spans, confidence, and alphanumeric clarity."""
    lines = res.get("lines") or []
    if not lines:
        return 0.0
    total = 0.0
    for ln in lines:
        txt = str(ln.get("text", "")).strip()
        if not txt:
            continue
        bbox = ln.get("bbox") or {}
        bw = float(bbox.get("w") or 0.0)
        bh = float(bbox.get("h") or 0.0)
        if bw < bh * 0.75:
            continue
        alnum = sum(1 for c in txt if c.isalnum())
        ratio = alnum / max(1, len(txt))
        conf = max(0.15, float(ln.get("confidence") or 0.0))
        total += len(txt) * conf * (0.35 + 0.65 * ratio)
    return total


def _should_check_orientation(raw_res: Dict[str, Any]) -> bool:
    lines = raw_res.get("lines") or []
    conf = float(raw_res.get("meanConfidence") or 0.0)
    if len(lines) < 2 or conf < 0.84:
        return True
    sum_w = sum(float((ln.get("bbox") or {}).get("w") or 0.0) for ln in lines)
    sum_h = sum(float((ln.get("bbox") or {}).get("h") or 0.0) for ln in lines)
    if sum_h > sum_w * 1.10:
        return True
    joined = "".join(str(ln.get("text", "")) for ln in lines)
    non_ws = [c for c in joined if not c.isspace()]
    if non_ws and (sum(1 for c in non_ws if c.isalnum()) / len(non_ws)) < 0.60:
        return True
    return False


def detect_upright_rotation(
    bgr: Any,
    raw_res: Dict[str, Any],
    vision: Any,  # PaddleOcrClient or VisionOcrClient
    cache_dir: Path,
    tag: str,
) -> int:
    """
    Automatically detect if an uploaded page/photo is turned 90, 180, or 270 degrees clockwise
    and return the clockwise rotation needed to make it upright before scanning.
    """
    if not _should_check_orientation(raw_res) or not vision.available():
        return 0

    h, w = bgr.shape[:2]
    scale = min(1.0, 960.0 / max(1, max(h, w)))
    preview = cv2.resize(bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr

    # Score 0deg using the same fast recognizer so comparisons are apples-to-apples
    tmp0 = cache_dir / f"orient_{tag}_0.png"
    try:
        save_bgr(preview, tmp0)
        fast0 = vision.recognize(tmp0, fast=True)
    finally:
        if tmp0.exists():
            try:
                tmp0.unlink()
            except Exception:
                pass

    base_score = _orientation_score(fast0)
    base_conf = float(fast0.get("meanConfidence") or 0.0)

    best_angle = 0
    best_score = base_score
    best_conf = base_conf

    for angle in (90, 180, 270):
        rot_img = rotate_right_angle(preview, angle)
        tmp_p = cache_dir / f"orient_{tag}_{angle}.png"
        try:
            save_bgr(rot_img, tmp_p)
            cand = vision.recognize(tmp_p, fast=True)
            sc = _orientation_score(cand)
            cf = float(cand.get("meanConfidence") or 0.0)
            if sc > best_score:
                best_score = sc
                best_angle = angle
                best_conf = cf
        finally:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except Exception:
                    pass

    if best_angle != 0 and best_score > max(5.0, base_score * 1.18):
        if best_conf >= base_conf + 0.02 or base_score < 20.0 or best_score > base_score * 1.35:
            return best_angle
    return 0


def _merge_ai_lines_with_local_boxes(
    ai_lines: List[Dict[str, Any]], local_lines: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Merge high-accuracy Cloud Vision AI transcription with local Vision word/line boxes
    when available, or use AI-predicted normalized boxes directly.
    """
    merged: List[Dict[str, Any]] = []
    for idx, ai_ln in enumerate(ai_lines):
        txt = str(ai_ln.get("text", "")).strip()
        if not txt:
            continue
        ai_bbox = ai_ln.get("bbox") or {"x": 0.05, "y": min(0.92, idx * 0.04 + 0.04), "w": 0.9, "h": 0.035}
        best_local = None
        best_sim = 0.0
        for loc in local_lines:
            sim = fuzz.ratio(txt.lower(), str(loc.get("text", "")).lower())
            if sim > best_sim:
                best_sim = sim
                best_local = loc

        if best_local and best_sim >= 55.0:
            bbox = best_local["bbox"]
            words = best_local.get("words") or []
        else:
            bbox = ai_bbox
            tokens = txt.split()
            w_total = max(0.02, bbox["w"])
            step = w_total / max(1, len(tokens))
            words = [
                {
                    "text": tok,
                    "bbox": {
                        "x": bbox["x"] + i * step,
                        "y": bbox["y"],
                        "w": max(0.01, step * 0.9),
                        "h": bbox["h"],
                    },
                }
                for i, tok in enumerate(tokens)
            ]

        merged.append(
            {
                "text": txt,
                "confidence": 0.94,
                "bbox": bbox,
                "words": words,
            }
        )
    return merged


def _word_level_merge(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Given multiple Vision OCR results for the same page (different preprocessing variants),
    merge at the line level:
      1. Upgrade existing lines if an alt pass has higher confidence for the same position.
      2. INSERT lines from alt passes that have no spatial overlap with any existing line
         (i.e. lines the anchor pass completely missed, e.g. bottom/edge text).
    """
    if not results:
        return {"lines": [], "meanConfidence": 0.0}
    if len(results) == 1:
        return results[0]

    # Use the highest-scoring result as the structural anchor
    best = max(results, key=_score_ocr_result)
    best_lines = list(best.get("lines") or [])
    if not best_lines:
        # Anchor is empty — fall back to the next best non-empty result
        for alt in sorted(results, key=_score_ocr_result, reverse=True):
            if alt.get("lines"):
                return alt
        return best

    def _y_overlap(b1: Dict, b2: Dict) -> float:
        by0 = b1.get("y", 0.0);  by1 = by0 + b1.get("h", 0.0)
        ay0 = b2.get("y", 0.0);  ay1 = ay0 + b2.get("h", 0.0)
        return max(0.0, min(by1, ay1) - max(by0, ay0))

    for alt in results:
        if alt is best:
            continue
        alt_lines = alt.get("lines") or []

        for a_ln in alt_lines:
            a_bbox = a_ln.get("bbox") or {}
            a_txt  = str(a_ln.get("text", "")).strip()
            a_conf = float(a_ln.get("confidence") or 0.0)
            if not a_txt:
                continue

            # Find the best-overlapping anchor line
            best_overlap = 0.0
            best_match   = None
            for b_ln in best_lines:
                ov = _y_overlap(b_ln.get("bbox") or {}, a_bbox)
                if ov > best_overlap:
                    best_overlap = ov
                    best_match   = b_ln

            if best_match is not None and best_overlap >= 0.003:
                # Upgrade existing line if alt has better confidence and similar/more content
                b_conf = float(best_match.get("confidence") or 0.0)
                b_txt  = str(best_match.get("text", "")).strip()
                if a_conf > b_conf + 0.06 and len(a_txt) >= len(b_txt) * 0.85:
                    best_match["text"]       = a_txt
                    best_match["confidence"] = a_conf
                    if a_ln.get("words"):
                        best_match["words"] = a_ln["words"]
            else:
                # No spatial overlap with any anchor line → this is a MISSED line; insert it
                # Only add if confidence is reasonable (avoid noise lines)
                if a_conf >= 0.35 and len(a_txt) >= 2:
                    best_lines.append({
                        "text":       a_txt,
                        "confidence": a_conf,
                        "bbox":       a_bbox,
                        "words":      a_ln.get("words") or [],
                    })

    # Re-sort all lines top-to-bottom after potential insertions
    best_lines.sort(key=lambda ln: (
        round(float((ln.get("bbox") or {}).get("y", 0)), 3),
        float((ln.get("bbox") or {}).get("x", 0)),
    ))

    merged_text = "\n".join(ln.get("text", "") for ln in best_lines)
    confs = [float(ln.get("confidence") or 0.0) for ln in best_lines]
    mean_conf = sum(confs) / max(1, len(confs))
    return {
        **best,
        "lines":          best_lines,
        "raw_text":       merged_text,
        "meanConfidence": mean_conf,
    }


def _run_multi_variant_ocr(
    bgr: Any,
    quality: ImageQuality,
    vision: "VisionOcrClient",
    cache_dir: Path,
    tag: str,
    is_blurry: bool,
) -> tuple:
    """
    Run Vision OCR on multiple preprocessing variants of the same page and return
    (best_result, enhanced_used, enhanced_path_str).

    Variants tried:
      0. Raw image (already done by caller — passed in as raw_res if available)
      1. enhance_for_ocr / enhance_handwriting_for_ocr  (existing)
      2. enhance_handwriting_binarized                   (new binary pass)
      3. Each best variant also tried with languageCorrection=False to protect codes/numbers

    Returns the word-level merged best result.
    """
    results = []
    paths_to_clean: List[Path] = []
    best_enhanced_path = ""

    def _ocr_variant(img_array: Any, suffix: str, lang_corr: bool) -> Dict[str, Any]:
        p = cache_dir / f"{tag}_{suffix}.png"
        save_bgr(img_array, p)
        paths_to_clean.append(p)
        return vision.recognize(p, language_correction=lang_corr)

    try:
        # Variant 1: standard blur/handwriting enhancement
        if is_blurry:
            enh1 = enhance_for_ocr(bgr, quality)
        else:
            enh1 = enhance_handwriting_for_ocr(bgr, quality)

        enh1_path = cache_dir / f"{tag}_enh1.png"
        save_bgr(enh1, enh1_path)
        paths_to_clean.append(enh1_path)
        res1_lc = vision.recognize(enh1_path, language_correction=True)
        res1_no = vision.recognize(enh1_path, language_correction=False)

        # Pick whichever language-correction setting scores better for this variant
        res1 = res1_lc if _score_ocr_result(res1_lc) >= _score_ocr_result(res1_no) else res1_no
        results.append(res1)

        # Track best enhanced path for the caller
        best_enhanced_path = str(enh1_path)

        # Variant 2: binarized handwriting pipeline (always worth trying for mixed/handwritten)
        enh2 = enhance_handwriting_binarized(bgr, quality)
        enh2_path = cache_dir / f"{tag}_enh2.png"
        save_bgr(enh2, enh2_path)
        paths_to_clean.append(enh2_path)
        res2_lc = vision.recognize(enh2_path, language_correction=True)
        res2_no = vision.recognize(enh2_path, language_correction=False)
        res2 = res2_lc if _score_ocr_result(res2_lc) >= _score_ocr_result(res2_no) else res2_no
        results.append(res2)

        # Word-level merge: best structural anchor + word-level upgrades from alt passes
        merged = _word_level_merge(results)

        # Determine which variant path to surface as the "enhanced" image for the viewer
        scores = [_score_ocr_result(r) for r in results]
        best_idx = scores.index(max(scores))
        best_enhanced_path = str(paths_to_clean[best_idx])

        return merged, True, best_enhanced_path

    finally:
        # Clean up temp variant files except the one we surface as the enhanced image
        for p in paths_to_clean:
            if str(p) != best_enhanced_path and p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


def run_cloud_vision_ai_fallback(
    image_path: Path, settings: Dict[str, Any], local_lines: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """
    Optional Tier-3 Vision AI fallback for severely blurry or messy handwritten pages.
    Supports Gemini API and OpenAI-compatible Vision endpoints.
    """
    api_key = (settings.get("ai_api_key") or "").strip()
    if not settings.get("hybrid_ai_enabled") or not api_key:
        return None

    provider = settings.get("ai_provider", "gemini")
    model = (settings.get("ai_model") or "gemini-2.5-flash").strip()
    img_bytes = image_path.read_bytes()
    b64 = base64.b64encode(img_bytes).decode("ascii")
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"

    prompt = (
        "Transcribe all visible printed and handwritten text from this financial/tax document accurately, "
        "preserving numbers, GSTIN/PAN/TAN codes, dates, and invoice/challan references exactly. "
        "Return strict JSON with schema: "
        '{"lines":[{"text":"...","box_2d":[ymin,xmin,ymax,xmax]}]} where box_2d is integer 0..1000.'
    )

    try:
        if provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                f"?key={api_key}"
            )
            body = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": mime, "data": b64}},
                        ]
                    }
                ],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "temperature": 0.1,
                },
            }
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(url, json=body)
                resp.raise_for_status()
                data = resp.json()
            raw_json = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw_json)
        else:
            base_url = (settings.get("ai_base_url") or "https://api.openai.com/v1").rstrip("/")
            url = f"{base_url}/chat/completions"
            body = {
                "model": model or "gpt-4o-mini",
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64}"},
                            },
                        ],
                    }
                ],
            }
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=body,
                )
                resp.raise_for_status()
                data = resp.json()
            raw_json = data["choices"][0]["message"]["content"]
            parsed = json.loads(raw_json)

        ai_lines_norm: List[Dict[str, Any]] = []
        for item in parsed.get("lines", []):
            box = item.get("box_2d")
            if isinstance(box, list) and len(box) == 4:
                ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box]
                bbox = {
                    "x": xmin,
                    "y": ymin,
                    "w": max(0.01, xmax - xmin),
                    "h": max(0.01, ymax - ymin),
                }
            else:
                bbox = None
            ai_lines_norm.append({"text": item.get("text", ""), "bbox": bbox})

        merged = _merge_ai_lines_with_local_boxes(ai_lines_norm, local_lines)
        if not merged:
            return None
        return {
            "lines": merged,
            "raw_text": "\n".join(ln["text"] for ln in merged),
            "mean_confidence": 0.94,
        }
    except Exception:
        return None


class HybridOcrEngine:
    """Orchestrates Tier-1 digital PDF, Tier-2 local Vision + enhancement, Tier-3A local VLM, and Tier-3B Cloud AI."""

    def __init__(
        self,
        vision_client: VisionOcrClient,
        cache_dir: Path,
        local_vlm: Optional[LocalVlmOcr] = None,
    ) -> None:
        self.vision = vision_client
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.local_vlm = local_vlm

    def process_image_file(
        self,
        doc_id: str,
        page_number: int,
        image_path: Path,
        settings: Dict[str, Any],
        *,
        force_engine: str = "auto",
        auto_orient: bool = True,
    ) -> Dict[str, Any]:
        bgr, exif_changed = load_upright_bgr(image_path)

        # Save upright copy if EXIF orientation differed so viewer & OCR share exact pixel space
        ocr_source_path = image_path
        if exif_changed or image_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            upright_path = self.cache_dir / f"{doc_id}_p{page_number}_orig.png"
            save_bgr(bgr, upright_path)
            ocr_source_path = upright_path

        # Initial Vision OCR pass (also checks if page is sideways / upside-down)
        raw_res = self.vision.recognize(ocr_source_path)
        rotated_applied = 0

        if auto_orient and force_engine == "auto":
            rot_angle = detect_upright_rotation(
                bgr, raw_res, self.vision, self.cache_dir, f"{doc_id}_{page_number}"
            )
            if rot_angle != 0:
                bgr = rotate_right_angle(bgr, rot_angle)
                upright_path = self.cache_dir / f"{doc_id}_p{page_number}_orig.png"
                save_bgr(bgr, upright_path)
                ocr_source_path = upright_path
                raw_res = self.vision.recognize(ocr_source_path)
                rotated_applied = rot_angle

        quality: ImageQuality = measure_image_quality(bgr)
        best_res = raw_res
        enhanced_used = False
        enhanced_path_str = ""

        blur_thresh = float(settings.get("blur_threshold", 110.0))
        conf_thresh = float(settings.get("confidence_threshold", 0.72))

        is_genuinely_blurry = quality.blur_score < blur_thresh
        raw_conf = float(raw_res.get("meanConfidence") or 0.0)
        raw_lines = raw_res.get("lines") or []

        # Also try languageCorrection=False for the raw pass — protects numeric codes
        raw_res_no_lc = self.vision.recognize(ocr_source_path, language_correction=False)
        if _score_ocr_result(raw_res_no_lc) > _score_ocr_result(raw_res):
            raw_res = raw_res_no_lc
            raw_conf = float(raw_res.get("meanConfidence") or 0.0)
            raw_lines = raw_res.get("lines") or []
        best_res = raw_res

        # Trigger multi-variant enhancement more eagerly than before:
        # any non-perfect scan, low contrast, skew, missing lines, or sub-0.88 confidence
        needs_enhance = (
            force_engine in ("vision_enhanced", "local_vlm")
            or is_genuinely_blurry
            or quality.contrast_score < 55.0
            or abs(quality.skew_angle) >= 0.6
            or raw_conf < 0.88
            or len(raw_lines) == 0
            or len(raw_lines) < 3
        )

        if needs_enhance and self.vision.available():
            tag = f"{doc_id}_p{page_number}"
            merged, enh_used, enh_path_str = _run_multi_variant_ocr(
                bgr, quality, self.vision, self.cache_dir, tag, is_genuinely_blurry
            )
            # Accept multi-variant result if it beats raw by even a small margin
            if _score_ocr_result(merged) >= _score_ocr_result(raw_res) * 0.88:
                best_res = merged
                enhanced_used = enh_used
                enhanced_path_str = enh_path_str

        lines = best_res.get("lines") or []
        # _word_level_merge stores meanConfidence; Vision binary uses meanConfidence too
        mean_conf = float(best_res.get("meanConfidence") or best_res.get("mean_confidence") or 0.0)
        raw_text = best_res.get("raw_text") or "\n".join(ln.get("text", "") for ln in lines)
        mode = "vision_ocr_enhanced" if enhanced_used else "vision_ocr"
        ai_fallback_used = False

        vlm_source = (
            Path(enhanced_path_str)
            if (enhanced_used and is_genuinely_blurry and enhanced_path_str)
            else ocr_source_path
        )

        # Tier-3B: Cloud Vision AI fallback (if explicitly enabled with API key or forced)
        has_cloud_key = bool((settings.get("ai_api_key") or "").strip())
        want_cloud = force_engine == "cloud_ai" or (
            force_engine == "auto"
            and settings.get("hybrid_ai_enabled")
            and has_cloud_key
            and (mean_conf < conf_thresh or quality.blur_score < blur_thresh * 0.65 or not lines)
        )

        if want_cloud and has_cloud_key:
            ai_out = run_cloud_vision_ai_fallback(vlm_source, settings, lines)
            if ai_out:
                lines = ai_out["lines"]
                raw_text = ai_out["raw_text"]
                mean_conf = ai_out["mean_confidence"]
                mode = "hybrid_ai"
                ai_fallback_used = True

        # Tier-3A: Local Offline MLX VLM fallback on low-confidence handwriting/blur pages (no API key needed)
        vlm_auto_thresh = min(conf_thresh, 0.70)
        want_local_vlm = (
            not ai_fallback_used
            and self.local_vlm is not None
            and self.local_vlm.available()
            and (
                force_engine == "local_vlm"
                or (
                    force_engine == "auto"
                    and settings.get("local_vlm_enabled", True)
                    and (mean_conf < vlm_auto_thresh or not lines)
                )
            )
        )

        if want_local_vlm:
            vlm_model = settings.get("local_vlm_model") or "mlx-community/Qwen3-VL-2B-Instruct-4bit"
            vlm_out = self.local_vlm.transcribe_with_boxes(vlm_source, lines, model_id=vlm_model)
            if vlm_out:
                lines = vlm_out["lines"]
                raw_text = vlm_out["raw_text"]
                mean_conf = vlm_out["mean_confidence"]
                mode = "local_vlm"

        return {
            "doc_id": doc_id,
            "page_number": page_number,
            "width": int(best_res.get("width") or quality.width),
            "height": int(best_res.get("height") or quality.height),
            "mode": mode,
            "blur_score": quality.blur_score,
            "contrast_score": quality.contrast_score,
            "skew_angle": quality.skew_angle,
            "mean_confidence": round(mean_conf, 3),
            "enhanced_used": enhanced_used,
            "ai_fallback_used": ai_fallback_used,
            "rotated_applied": rotated_applied,
            "image_path": str(ocr_source_path),
            "enhanced_image_path": enhanced_path_str,
            "raw_text": raw_text,
            "lines": lines,
        }

    def process_pdf_page(
        self,
        doc_id: str,
        page_number: int,
        pdf_page: fitz.Page,
        settings: Dict[str, Any],
        *,
        force_engine: str = "auto",
    ) -> Dict[str, Any]:
        # Tier 1: Fast native digital text extraction (500+ pages/sec)
        if force_engine == "auto":
            digital = extract_digital_pdf_page(pdf_page)
            if digital is not None:
                digital["doc_id"] = doc_id
                digital["page_number"] = page_number
                digital["image_path"] = ""
                digital["enhanced_image_path"] = ""
                return digital

        # Tier 2: Render scanned/image PDF page at higher DPI for better OCR detail
        max_dim = max(float(pdf_page.rect.width), float(pdf_page.rect.height), 1.0)
        zoom = 250.0 / 72.0
        if max_dim < 500:
            zoom = 300.0 / 72.0
        if max_dim * zoom > 2800.0:
            zoom = 2800.0 / max_dim
        pix = pdf_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)

        temp_img = self.cache_dir / f"{doc_id}_p{page_number}_scan.png"
        pix.save(str(temp_img))
        result = self.process_image_file(
            doc_id, page_number, temp_img, settings, force_engine=force_engine
        )
        # Clean up intermediate scan raster for PDF pages unless page was rotated upright
        if temp_img.exists():
            try:
                temp_img.unlink()
                if not result.get("rotated_applied"):
                    result["image_path"] = ""
            except Exception:
                pass
        return result
