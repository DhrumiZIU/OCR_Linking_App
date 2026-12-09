import base64
import json
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import pymupdf as fitz  # PyMuPDF
import httpx
from rapidfuzz import fuzz

from image_enhance import (
    ImageQuality,
    enhance_for_ocr,
    enhance_handwriting_for_ocr,
    load_upright_bgr,
    measure_image_quality,
    rotate_right_angle,
    save_bgr,
)
from local_vlm import LocalVlmOcr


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
    vision: VisionOcrClient,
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
        needs_enhance = (
            force_engine == "vision_enhanced"
            or is_genuinely_blurry
            or quality.contrast_score < 40.0
            or abs(quality.skew_angle) >= 0.8
            or raw_conf < conf_thresh
            or len(raw_lines) == 0
            or (len(raw_lines) > 0 and raw_conf < 0.82 and quality.blur_score < blur_thresh * 1.3)
        )

        if needs_enhance:
            enhanced_bgr = (
                enhance_for_ocr(bgr, quality)
                if is_genuinely_blurry or force_engine == "vision_enhanced"
                else enhance_handwriting_for_ocr(bgr, quality)
            )
            enh_path = self.cache_dir / f"{doc_id}_p{page_number}_enh.png"
            save_bgr(enhanced_bgr, enh_path)
            enh_res = self.vision.recognize(enh_path)
            # Prefer enhanced image when it scores at least as well (lower ratio = more eager)
            thresh_ratio = 0.90 if is_genuinely_blurry or force_engine == "vision_enhanced" else 0.97
            if _score_ocr_result(enh_res) >= _score_ocr_result(raw_res) * thresh_ratio:
                best_res = enh_res
                enhanced_used = True
                enhanced_path_str = str(enh_path)

        lines = best_res.get("lines") or []
        mean_conf = float(best_res.get("meanConfidence") or 0.0)
        raw_text = "\n".join(ln.get("text", "") for ln in lines)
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
