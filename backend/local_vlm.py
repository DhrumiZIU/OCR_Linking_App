import gc
import platform
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
from rapidfuzz import fuzz


def _norm_tok(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _union_bbox(boxes: List[Dict[str, float]]) -> Dict[str, float]:
    valid = [b for b in boxes if b and b.get("w", 0) > 0]
    if not valid:
        return {"x": 0.05, "y": 0.05, "w": 0.9, "h": 0.035}
    x0 = min(b["x"] for b in valid)
    y0 = min(b["y"] for b in valid)
    x1 = max(b["x"] + b["w"] for b in valid)
    y1 = max(b["y"] + b["h"] for b in valid)
    return {
        "x": round(x0, 5),
        "y": round(y0, 5),
        "w": round(max(0.008, x1 - x0), 5),
        "h": round(max(0.008, y1 - y0), 5),
    }


class LocalVlmOcr:
    """
    Fast, 100% free offline Vision-Language Model OCR using Apple MLX (mlx-vlm).
    Lazily loads Qwen3-VL-2B-Instruct-4bit from local HF cache when cached.
    """

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._config = None
        self._loaded_model_id = ""
        self._last_used = 0.0

    def available(self) -> bool:
        # mlx-vlm only runs on Apple Silicon (macOS + arm64)
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            return False
        try:
            import mlx_vlm  # noqa: F401
            return True
        except Exception:
            return False

    def _is_cached(self, model_id: str) -> bool:
        try:
            from huggingface_hub import try_to_load_from_cache
            cfg = try_to_load_from_cache(model_id, "config.json")
            return isinstance(cfg, str) and Path(cfg).exists()
        except Exception:
            return False

    def _ensure_loaded(self, model_id: str) -> None:
        if self._model is not None and self._loaded_model_id == model_id:
            self._last_used = time.time()
            return
        self.unload()
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        local_only = self._is_cached(model_id)
        try:
            self._model, self._processor = load(model_id, local_files_only=local_only)
            self._config = load_config(model_id, local_files_only=local_only)
        except TypeError:
            self._model, self._processor = load(model_id)
            self._config = load_config(model_id)
        self._loaded_model_id = model_id
        self._last_used = time.time()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._config = None
        self._loaded_model_id = ""
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    def _prepare_resized_image(self, image_path: Path, max_dim: int = 1220) -> Path:
        img = cv2.imread(str(image_path))
        if img is None:
            return image_path
        h, w = img.shape[:2]
        if max(h, w) <= max_dim:
            return image_path
        scale = max_dim / float(max(h, w))
        resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        out = self.cache_dir / f"vlm_tmp_{image_path.stem}.png"
        cv2.imwrite(str(out), resized)
        return out

    def _run_prompt(self, img_path: Path, model_id: str, prompt: str, max_tokens: int = 750) -> str:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template
        import mlx.core as mx

        self._ensure_loaded(model_id)
        formatted = apply_chat_template(self._processor, self._config, prompt, num_images=1)
        res = generate(
            self._model,
            self._processor,
            formatted,
            [str(img_path)],
            max_tokens=max_tokens,
            temp=0.0,
            repetition_penalty=1.12,
            verbose=False,
        )
        self._last_used = time.time()
        try:
            mx.clear_cache()
        except Exception:
            pass
        return getattr(res, "text", str(res)).strip()

    def transcribe_with_boxes(
        self,
        image_path: Path,
        local_lines: List[Dict[str, Any]],
        model_id: str = "mlx-community/Qwen3-VL-2B-Instruct-4bit",
    ) -> Optional[Dict[str, Any]]:
        if not self.available():
            return None

        with self._lock:
            tmp_files: List[Path] = []
            try:
                prompt = (
                    "Transcribe every visible line of text in this image verbatim. "
                    "CRITICAL: Keep the EXACT visual line breaks from the image — put a newline after every single visual line, "
                    "do NOT merge lines into a paragraph. Preserve numbers, amounts, dates, and GSTIN/PAN/TAN codes accurately. "
                    "Output plain text lines only."
                )
                prep = self._prepare_resized_image(image_path, max_dim=1220)
                if prep != image_path:
                    tmp_files.append(prep)
                out = self._run_prompt(prep, model_id, prompt, max_tokens=760)
                raw_lines_text = [ln.strip() for ln in out.splitlines() if ln.strip()]

                if not raw_lines_text:
                    return None

                aligned_lines = self._align_lines_to_boxes(raw_lines_text, local_lines)
                return {
                    "lines": aligned_lines,
                    "raw_text": "\n".join(ln["text"] for ln in aligned_lines),
                    "mean_confidence": 0.90,
                }
            except Exception:
                return None
            finally:
                for p in tmp_files:
                    if p != image_path and p.exists():
                        try:
                            p.unlink()
                        except Exception:
                            pass

    def _map_words_inside_line(
        self, line_text: str, line_bbox: Dict[str, float], vision_words: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Map transcribed words onto Vision's detected word boxes inside the same line."""
        tokens = line_text.split()
        if not tokens:
            return []

        n_tok = len(tokens)
        n_vis = len(vision_words)

        if n_vis == 0:
            # Character-proportional horizontal slice fallback
            total_chars = max(1, len(line_text))
            out: List[Dict[str, Any]] = []
            cursor = 0
            for tok in tokens:
                pos = line_text.find(tok, cursor)
                if pos < 0:
                    pos = cursor
                wx = line_bbox["x"] + (pos / total_chars) * line_bbox["w"]
                ww = max(0.008, (len(tok) / total_chars) * line_bbox["w"])
                out.append(
                    {
                        "text": tok,
                        "bbox": {
                            "x": round(wx, 5),
                            "y": line_bbox["y"],
                            "w": round(min(1.0 - wx, ww), 5),
                            "h": line_bbox["h"],
                        },
                    }
                )
                cursor = pos + len(tok)
            return out

        if n_tok == n_vis:
            return [{"text": tok, "bbox": vision_words[i]["bbox"]} for i, tok in enumerate(tokens)]

        # Monotonic fuzzy matching to anchor matching words in the line
        anchors: Dict[int, int] = {}
        vis_cursor = 0
        for ti, tok in enumerate(tokens):
            tn = _norm_tok(tok)
            if len(tn) < 2:
                continue
            best_vi = -1
            best_sim = 0.0
            search_end = min(n_vis, vis_cursor + max(4, (n_vis - vis_cursor) // 2 + 2))
            for vi in range(vis_cursor, search_end):
                vn = _norm_tok(vision_words[vi].get("text", ""))
                if not vn:
                    continue
                sim = fuzz.ratio(tn, vn)
                if sim > best_sim:
                    best_sim = sim
                    best_vi = vi
            min_sim = 74.0 if len(tn) <= 3 else 62.0
            if best_vi >= 0 and best_sim >= min_sim:
                anchors[ti] = best_vi
                vis_cursor = best_vi + 1

        # Interpolate un-anchored words strictly monotonically left-to-right between anchors
        sorted_anc = sorted(anchors.items())
        out = []
        for ti, tok in enumerate(tokens):
            if ti in anchors:
                bbox = vision_words[anchors[ti]]["bbox"]
            else:
                prev_a = [a for a in sorted_anc if a[0] < ti]
                next_a = [a for a in sorted_anc if a[0] > ti]
                if prev_a and next_a:
                    t0, v0 = prev_a[-1]
                    t1, v1 = next_a[0]
                    b0 = vision_words[v0]["bbox"]
                    b1 = vision_words[v1]["bbox"]
                    span_start = b0["x"] + b0["w"]
                    span_end = max(span_start + 0.01, b1["x"])
                    frac = (ti - t0) / max(1, t1 - t0)
                    wx = span_start + frac * (span_end - span_start) * 0.7
                    ww = max(0.012, min(span_end - wx, (span_end - span_start) / max(1, t1 - t0)))
                    bbox = {
                        "x": round(max(0.0, min(0.98, wx)), 5),
                        "y": line_bbox["y"],
                        "w": round(max(0.012, ww), 5),
                        "h": line_bbox["h"],
                    }
                elif prev_a:
                    t0, v0 = prev_a[-1]
                    b0 = vision_words[v0]["bbox"]
                    rem_start = b0["x"] + b0["w"]
                    rem_end = max(rem_start + 0.02, line_bbox["x"] + line_bbox["w"])
                    rem_cnt = max(1, n_tok - 1 - t0)
                    step_w = (rem_end - rem_start) / rem_cnt
                    wx = rem_start + (ti - t0 - 1) * step_w
                    bbox = {
                        "x": round(max(0.0, min(0.98, wx)), 5),
                        "y": line_bbox["y"],
                        "w": round(max(0.012, min(1.0 - wx, step_w * 0.9)), 5),
                        "h": line_bbox["h"],
                    }
                elif next_a:
                    t1, v1 = next_a[0]
                    b1 = vision_words[v1]["bbox"]
                    pre_start = min(line_bbox["x"], b1["x"])
                    pre_end = max(pre_start + 0.02, b1["x"])
                    step_w = (pre_end - pre_start) / max(1, t1)
                    wx = pre_start + ti * step_w
                    bbox = {
                        "x": round(max(0.0, min(0.98, wx)), 5),
                        "y": line_bbox["y"],
                        "w": round(max(0.012, min(1.0 - wx, step_w * 0.9)), 5),
                        "h": line_bbox["h"],
                    }
                else:
                    step_w = line_bbox["w"] / max(1, n_tok)
                    wx = line_bbox["x"] + ti * step_w
                    bbox = {
                        "x": round(wx, 5),
                        "y": line_bbox["y"],
                        "w": round(max(0.012, step_w * 0.9), 5),
                        "h": line_bbox["h"],
                    }
            out.append({"text": tok, "bbox": bbox})
        return out

    def _align_via_word_anchors(
        self, vlm_tokens: List[str], sorted_local: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        When VLM outputs a single merged paragraph despite visual line breaks,
        reconstruct visual lines by anchoring VLM words against Vision's spatial WordBoxes.
        """
        flat_vis: List[Tuple[int, Dict[str, Any]]] = []
        for li, loc in enumerate(sorted_local):
            v_words = loc.get("words") or [{"text": loc.get("text", ""), "bbox": loc["bbox"]}]
            for wb in v_words:
                flat_vis.append((li, wb))

        if not flat_vis:
            return []

        n_tok = len(vlm_tokens)
        n_vis = len(flat_vis)

        # Find monotonic high-confidence word anchors across the full sequence
        tok_to_vis: Dict[int, int] = {}
        vis_ptr = 0
        for ti, tok in enumerate(vlm_tokens):
            tn = _norm_tok(tok)
            if len(tn) < 3:
                continue
            best_vi = -1
            best_sim = 0.0
            window_end = min(n_vis, vis_ptr + max(18, n_vis // 3))
            for vi in range(vis_ptr, window_end):
                vn = _norm_tok(flat_vis[vi][1].get("text", ""))
                if not vn:
                    continue
                sim = fuzz.ratio(tn, vn)
                if sim > best_sim:
                    best_sim = sim
                    best_vi = vi
                    if sim >= 95.0:
                        break
            if best_vi >= 0 and best_sim >= 68.0:
                tok_to_vis[ti] = best_vi
                vis_ptr = best_vi + 1

        # Group VLM tokens into lines according to matched/interpolated visual line index
        line_buckets: Dict[int, List[Tuple[str, Dict[str, float]]]] = {}
        first_line_y = sorted_local[0]["bbox"]["y"]
        avg_line_h = sum(l["bbox"]["h"] for l in sorted_local) / max(1, len(sorted_local))

        sorted_anchors = sorted(tok_to_vis.items())
        for ti, tok in enumerate(vlm_tokens):
            if ti in tok_to_vis:
                vi = tok_to_vis[ti]
                li, wb = flat_vis[vi]
                line_buckets.setdefault(li, []).append((tok, wb["bbox"]))
            else:
                # Interpolate visual line index using nearest surrounding anchors
                prev_a = [a for a in sorted_anchors if a[0] < ti]
                next_a = [a for a in sorted_anchors if a[0] > ti]
                if not prev_a and next_a:
                    # Tokens BEFORE the first Vision line (e.g. missed top line) -> place at line -1
                    first_vi = next_a[0][1]
                    first_li = flat_vis[first_vi][0]
                    li = first_li - 1 if first_li == 0 and next_a[0][0] >= 4 else first_li
                    y_top = max(0.01, first_line_y - avg_line_h * 1.15)
                    box = {"x": 0.05, "y": round(y_top, 5), "w": 0.9, "h": round(avg_line_h, 5)}
                    line_buckets.setdefault(li, []).append((tok, box))
                elif prev_a and not next_a:
                    last_vi = prev_a[-1][1]
                    last_li = flat_vis[last_vi][0]
                    tail_dist = ti - prev_a[-1][0]
                    li = last_li + (1 if tail_dist > 12 else 0)
                    y_bot = min(0.94, sorted_local[-1]["bbox"]["y"] + avg_line_h * 1.15)
                    box = (
                        sorted_local[li]["bbox"]
                        if li < len(sorted_local)
                        else {"x": 0.05, "y": round(y_bot, 5), "w": 0.4, "h": round(avg_line_h, 5)}
                    )
                    line_buckets.setdefault(li, []).append((tok, box))
                elif prev_a and next_a:
                    t0, v0 = prev_a[-1]
                    t1, v1 = next_a[0]
                    frac = (ti - t0) / max(1, t1 - t0)
                    vi = min(n_vis - 1, max(0, int(round(v0 + frac * (v1 - v0)))))
                    li, wb = flat_vis[vi]
                    line_buckets.setdefault(li, []).append((tok, wb["bbox"]))
                else:
                    est_li = min(len(sorted_local) - 1, int((ti / max(1, n_tok)) * len(sorted_local)))
                    line_buckets.setdefault(est_li, []).append((tok, sorted_local[est_li]["bbox"]))

        out_lines: List[Dict[str, Any]] = []
        for li in sorted(line_buckets.keys()):
            items = line_buckets[li]
            txt = " ".join(t for t, _ in items)
            if 0 <= li < len(sorted_local):
                loc = sorted_local[li]
                words_mapped = self._map_words_inside_line(txt, loc["bbox"], loc.get("words") or [])
                line_box = loc["bbox"]
            else:
                line_box = _union_bbox([b for _, b in items])
                words_mapped = self._map_words_inside_line(txt, line_box, [])
            out_lines.append(
                {
                    "text": txt,
                    "confidence": 0.90,
                    "bbox": line_box,
                    "words": words_mapped,
                }
            )
        return out_lines

    def _align_lines_to_boxes(
        self, vlm_lines: List[str], local_lines: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Align transcribed VLM lines and individual words to spatial bounding boxes
        detected by Apple Vision so tapping ANY word highlights the exact word on the document.
        """
        sorted_local = sorted(local_lines, key=lambda l: (l["bbox"]["y"], l["bbox"]["x"]))
        n_vlm = len(vlm_lines)
        n_loc = len(sorted_local)

        # If VLM merged multiple lines into a paragraph, split and anchor word-by-word
        if n_loc >= 2 and n_vlm <= max(1, n_loc // 2):
            all_tokens = " ".join(vlm_lines).split()
            anchored = self._align_via_word_anchors(all_tokens, sorted_local)
            if anchored:
                return anchored

        # Match each VLM line monotonically to its closest Vision line by fuzzy text + position
        matched_loc_for_vlm: Dict[int, int] = {}
        loc_cursor = 0
        for vi, txt in enumerate(vlm_lines):
            if n_loc == 0:
                break
            best_li = -1
            best_sim = 0.0
            for li in range(loc_cursor, n_loc):
                sim = fuzz.ratio(txt.lower(), str(sorted_local[li].get("text", "")).lower())
                if sim > best_sim:
                    best_sim = sim
                    best_li = li
            if best_li >= 0 and best_sim >= 48.0:
                matched_loc_for_vlm[vi] = best_li
                loc_cursor = best_li + 1

        out: List[Dict[str, Any]] = []
        for idx, txt in enumerate(vlm_lines):
            matched_loc = None
            if idx in matched_loc_for_vlm:
                matched_loc = sorted_local[matched_loc_for_vlm[idx]]
                bbox = matched_loc["bbox"]
            elif n_loc > 0:
                # Interpolate between surrounding matched line anchors
                prev_m = [k for k in matched_loc_for_vlm if k < idx]
                next_m = [k for k in matched_loc_for_vlm if k > idx]
                if prev_m and next_m:
                    k0, k1 = prev_m[-1], next_m[0]
                    l0, l1 = matched_loc_for_vlm[k0], matched_loc_for_vlm[k1]
                    frac = (idx - k0) / max(1, k1 - k0)
                    est_li = min(n_loc - 1, max(0, int(round(l0 + frac * (l1 - l0)))))
                    if est_li not in matched_loc_for_vlm.values():
                        matched_loc = sorted_local[est_li]
                        bbox = matched_loc["bbox"]
                    else:
                        y0, y1 = sorted_local[l0]["bbox"]["y"], sorted_local[l1]["bbox"]["y"]
                        h_box = sorted_local[l0]["bbox"]["h"]
                        bbox = {"x": 0.05, "y": round(y0 + frac * (y1 - y0), 5), "w": 0.9, "h": h_box}
                else:
                    mapped_idx = min(n_loc - 1, int(round((idx / max(1, n_vlm - 1)) * (n_loc - 1))))
                    matched_loc = sorted_local[mapped_idx]
                    bbox = matched_loc["bbox"]
            else:
                y = min(0.92, 0.05 + (idx / max(1, n_vlm)) * 0.85)
                h_box = min(0.05, 0.82 / max(1, n_vlm))
                bbox = {"x": 0.05, "y": round(y, 4), "w": 0.90, "h": round(h_box, 4)}

            vision_words = matched_loc.get("words") if matched_loc else []
            words = self._map_words_inside_line(txt, bbox, vision_words or [])
            out.append(
                {
                    "text": txt,
                    "confidence": 0.90,
                    "bbox": bbox,
                    "words": words,
                }
            )
        return out
