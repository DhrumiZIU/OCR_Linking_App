import atexit
import csv
import hashlib
import io
import json
import os
import re
import shutil
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import pymupdf as fitz  # PyMuPDF
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from db import Database
from image_enhance import load_upright_bgr, rotate_right_angle, save_bgr
from local_vlm import LocalVlmOcr
from matcher import reconcile_entities
from ocr_engine import HybridOcrEngine, VisionOcrClient, EasyOcrClient, create_ocr_client
from sample_generator import generate_sample_tax_pack
from tax_parser import classify_document, extract_entities_from_page

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("TAXLENS_DATA_DIR", str(BASE_DIR / "data")))
UPLOAD_DIR = DATA_DIR / "uploads"
CACHE_DIR = DATA_DIR / "cache"
DB_PATH = DATA_DIR / "taxlens.db"
VISION_BIN = BASE_DIR / "bin" / "vision_ocr"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

db = Database(DB_PATH)
vision_client = create_ocr_client()  # PaddleOCR (all OS) or Swift Vision on Mac
local_vlm = LocalVlmOcr(CACHE_DIR)
ocr_engine = HybridOcrEngine(vision_client, CACHE_DIR, local_vlm=local_vlm)
executor = ThreadPoolExecutor(max_workers=2)

atexit.register(vision_client.close)
atexit.register(local_vlm.unload)

app = FastAPI(title="TaxLens OCR Local Engine", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngestPathsRequest(BaseModel):
    paths: List[str]
    doc_type: str = "auto"


class ReconcileRequest(BaseModel):
    name: Optional[str] = None
    source_doc_id: str
    target_doc_id: str


class SettingsUpdateRequest(BaseModel):
    local_vlm_enabled: Optional[bool] = None
    local_vlm_model: Optional[str] = None
    hybrid_ai_enabled: Optional[bool] = None
    ai_provider: Optional[str] = None
    ai_api_key: Optional[str] = None
    ai_model: Optional[str] = None
    ai_base_url: Optional[str] = None
    blur_threshold: Optional[float] = None
    confidence_threshold: Optional[float] = None


class ReocrRequest(BaseModel):
    engine: str = "auto"


class UpdatePageTextRequest(BaseModel):
    raw_text: str


class RotatePageRequest(BaseModel):
    angle: int = 90


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:16]


def _is_pdf_file(path: Path) -> bool:
    if path.suffix.lower() == ".pdf":
        return True
    try:
        with path.open("rb") as f:
            return f.read(5) == b"%PDF-"
    except Exception:
        return False


def _ingest_document_job(doc_id: str, stored_path: Path, requested_doc_type: str) -> None:
    t0 = time.perf_counter()
    settings = db.get_settings()

    digital_pages = 0
    ocr_pages = 0
    enhanced_pages = 0
    ai_pages = 0
    conf_sum = 0.0
    total_entities = 0
    amount_sum = 0.0
    resolved_doc_type = requested_doc_type

    try:
        db.update_document_progress(doc_id, status="processing")

        if _is_pdf_file(stored_path):
            pdf = fitz.open(str(stored_path))
            try:
                if pdf.needs_pass:
                    # Try blank password (common on Indian tax/bank PDFs with owner lock)
                    if not pdf.authenticate(""):
                        raise ValueError(
                            "This PDF is password-protected. Please unlock it before importing."
                        )

                total_pages = len(pdf)
                if total_pages <= 0:
                    raise ValueError("PDF has 0 pages.")
                db.update_document_progress(doc_id, total_pages=total_pages, processed_pages=0)

                sample_text_parts: List[str] = []
                pending_pages: List[Dict[str, Any]] = []
                pending_entities: List[Dict[str, Any]] = []

                for p_idx in range(total_pages):
                    page_num = p_idx + 1
                    try:
                        pdf_page = pdf[p_idx]
                        page_data = ocr_engine.process_pdf_page(
                            doc_id, page_num, pdf_page, settings
                        )
                    except Exception as page_exc:
                        page_data = {
                            "doc_id": doc_id,
                            "page_number": page_num,
                            "width": 595,
                            "height": 842,
                            "mode": "digital_pdf",
                            "blur_score": 0.0,
                            "contrast_score": 0.0,
                            "skew_angle": 0.0,
                            "mean_confidence": 0.0,
                            "enhanced_used": False,
                            "ai_fallback_used": False,
                            "image_path": "",
                            "enhanced_image_path": "",
                            "raw_text": f"[Page {page_num} skipped: {page_exc}]",
                            "lines": [],
                        }

                    pending_pages.append(page_data)

                    mode = page_data["mode"]
                    if mode == "digital_pdf":
                        digital_pages += 1
                    else:
                        ocr_pages += 1
                    if page_data.get("enhanced_used"):
                        enhanced_pages += 1
                    if page_data.get("ai_fallback_used"):
                        ai_pages += 1
                    conf_sum += float(page_data.get("mean_confidence") or 0.0)

                    if p_idx < 3:
                        sample_text_parts.append(page_data.get("raw_text", ""))
                    if p_idx == min(2, total_pages - 1) and resolved_doc_type in ("auto", "other", ""):
                        resolved_doc_type = classify_document(
                            "\n".join(sample_text_parts), stored_path.name
                        )
                        db.update_document_progress(doc_id, doc_type=resolved_doc_type)

                    doc_type_for_parse = (
                        resolved_doc_type if resolved_doc_type not in ("auto", "") else "other"
                    )
                    try:
                        ents = extract_entities_from_page(page_data, doc_type_for_parse)
                    except Exception:
                        ents = []
                    if ents:
                        pending_entities.extend(ents)
                        total_entities += len(ents)
                        amount_sum += sum(float(e.get("total_amount") or 0.0) for e in ents)

                    # Flush early on page 1 so viewer renders right away, then batch every 20 pages
                    if page_num <= 2 or len(pending_pages) >= 20 or page_num == total_pages:
                        db.upsert_pages_batch(pending_pages)
                        pending_pages.clear()

                    if len(pending_entities) >= 60 or page_num == total_pages:
                        db.insert_entities_batch(pending_entities)
                        pending_entities.clear()

                    if page_num <= 2 or page_num % 10 == 0 or page_num == total_pages:
                        db.update_document_progress(doc_id, processed_pages=page_num)
            finally:
                pdf.close()
        else:
            # Image document (JPG, PNG, TIFF, HEIC, WEBP, BMP)
            db.update_document_progress(doc_id, total_pages=1, processed_pages=0)
            page_data = ocr_engine.process_image_file(doc_id, 1, stored_path, settings)
            db.upsert_page(page_data)

            ocr_pages = 1
            if page_data.get("enhanced_used"):
                enhanced_pages = 1
            if page_data.get("ai_fallback_used"):
                ai_pages = 1
            conf_sum = float(page_data.get("mean_confidence") or 0.0)

            if resolved_doc_type in ("auto", "other", ""):
                resolved_doc_type = classify_document(
                    page_data.get("raw_text", ""), stored_path.name
                )
                db.update_document_progress(doc_id, doc_type=resolved_doc_type)

            doc_type_for_parse = (
                resolved_doc_type if resolved_doc_type not in ("auto", "") else "other"
            )
            ents = extract_entities_from_page(page_data, doc_type_for_parse)
            if ents:
                db.insert_entities_batch(ents)
                total_entities = len(ents)
                amount_sum = sum(float(e.get("total_amount") or 0.0) for e in ents)

            total_pages = 1
            db.update_document_progress(doc_id, processed_pages=1)

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "total_pages": total_pages,
            "digital_pages": digital_pages,
            "ocr_pages": ocr_pages,
            "enhanced_pages": enhanced_pages,
            "ai_fallback_pages": ai_pages,
            "avg_confidence": round(conf_sum / max(1, total_pages), 3),
            "total_entities": total_entities,
            "total_amount_sum": round(amount_sum, 2),
            "ingest_seconds": elapsed,
        }
        db.update_document_progress(
            doc_id,
            status="ready",
            error_message="",
            doc_type=resolved_doc_type if resolved_doc_type != "auto" else "other",
            summary=summary,
        )
    except Exception as exc:
        db.update_document_progress(
            doc_id,
            status="failed",
            error_message=str(exc),
        )


def _enqueue_file(
    src_path: Path, filename: str, doc_type: str, mime_type: str = "", move_src: bool = False
) -> Dict[str, Any]:
    doc_id = str(uuid.uuid4())
    ext = Path(filename).suffix.lower() or src_path.suffix.lower() or ".bin"
    dest_path = UPLOAD_DIR / f"{doc_id}{ext}"
    if src_path.resolve() != dest_path.resolve():
        if move_src:
            shutil.move(str(src_path), str(dest_path))
        else:
            shutil.copy2(src_path, dest_path)

    doc_record = {
        "id": doc_id,
        "filename": filename,
        "stored_path": str(dest_path),
        "doc_type": doc_type if doc_type != "auto" else "other",
        "mime_type": mime_type,
        "total_pages": 0,
        "processed_pages": 0,
        "status": "queued",
        "file_hash": _sha256_file(dest_path),
        "summary": {},
        "created_at": _now_iso(),
    }
    db.insert_document(doc_record)
    executor.submit(_ingest_document_job, doc_id, dest_path, doc_type)
    return db.get_document(doc_id) or doc_record


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "ocr_engine": type(vision_client).__name__,
        "ocr_available": vision_client.available(),
        "local_vlm": local_vlm.available(),
        "db_path": str(DB_PATH),
        "version": "0.2.0",
    }


@app.get("/api/settings")
def get_settings() -> Dict[str, Any]:
    s = db.get_settings()
    key = s.get("ai_api_key", "")
    masked = (key[:4] + "..." + key[-4:]) if len(key) >= 10 else ("••••" if key else "")
    return {
        **s,
        "ai_api_key": "",
        "ai_api_key_set": bool(key),
        "ai_api_key_masked": masked,
    }


@app.put("/api/settings")
def update_settings(payload: SettingsUpdateRequest) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    for field, val in payload.model_dump(exclude_none=True).items():
        if field == "ai_api_key" and val == "":
            continue
        updates[field] = val
    db.update_settings(updates)
    return get_settings()


_SUPPORTED_DOC_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".heic", ".webp", ".bmp"
}

# Magic-byte signatures for allowed document types
_BLOCKED_EXTENSIONS = {
    ".exe", ".dll", ".so", ".dylib", ".bat", ".cmd", ".sh", ".ps1",
    ".vbs", ".js", ".py", ".rb", ".php", ".pl", ".docm", ".xlsm",
    ".pptm", ".dotm", ".xltm", ".potm", ".ppam", ".jar", ".class",
    ".com", ".scr", ".lnk", ".msi", ".dmg", ".app",
}
_ZIP_MAX_RATIO = 50
_ZIP_MAX_UNCOMPRESSED = 500 * 1024 * 1024  # 500 MB


def _validate_upload_file(path: Path, original_filename: str) -> None:
    """
    Raise HTTPException if the file appears dangerous.
    Checks: blocked extension, magic bytes mismatch, ZIP bomb.
    Does NOT execute or interpret any content — purely structural checks.
    OCR accuracy is unaffected: only the file container is inspected, not OCR processing.
    """
    ext = Path(original_filename).suffix.lower()

    if ext in _BLOCKED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type '{ext}' is not allowed for security reasons.",
        )

    # ZIP: check for bombs and blocked inner files
    if ext == ".zip" or zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path, "r") as zf:
                total_compressed = sum(i.compress_size for i in zf.infolist())
                total_uncompressed = sum(i.file_size for i in zf.infolist())
                if total_uncompressed > _ZIP_MAX_UNCOMPRESSED:
                    raise HTTPException(
                        status_code=400,
                        detail="ZIP archive exceeds the maximum allowed uncompressed size (500 MB).",
                    )
                if total_compressed > 0 and (total_uncompressed / total_compressed) > _ZIP_MAX_RATIO:
                    raise HTTPException(
                        status_code=400,
                        detail="ZIP archive has a suspicious compression ratio and was rejected.",
                    )
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    member_ext = Path(member.filename).suffix.lower()
                    if member_ext in _BLOCKED_EXTENSIONS:
                        raise HTTPException(
                            status_code=400,
                            detail=f"ZIP contains a blocked file type: '{member_ext}'.",
                        )
        except zipfile.BadZipFile:
            pass
        return

    # PDF: verify magic bytes; reject embedded JavaScript (catalog-level, not content)
    file_header = path.read_bytes()[:1024]
    if ext == ".pdf" or file_header[:5] == b"%PDF-":
        if b"%PDF-" not in file_header:
            raise HTTPException(
                status_code=400,
                detail="File does not appear to be a valid PDF.",
            )
        try:
            sample = path.read_bytes()[:65536]
            if re.search(rb"/JavaScript\s", sample) or re.search(rb"/JS\s*<<", sample):
                raise HTTPException(
                    status_code=400,
                    detail="PDF contains embedded JavaScript and was rejected for security.",
                )
        except HTTPException:
            raise
        except Exception:
            pass
        return

    # Images: quick magic-byte check (doesn't affect OCR — just validates container)
    if ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        header = file_header[:16]
        is_png = header[:8] == b"\x89PNG\r\n\x1a\n"
        is_jpg = header[:3] == b"\xff\xd8\xff"
        is_tif = header[:4] in (b"II*\x00", b"MM\x00*")
        is_bmp = header[:2] == b"BM"
        is_webp = header[:4] == b"RIFF" and header[8:12] == b"WEBP"
        allowed = is_png or is_jpg or is_tif or is_bmp or is_webp
        if not allowed:
            raise HTTPException(
                status_code=400,
                detail=f"File magic bytes do not match extension '{ext}'. Upload rejected.",
            )


def _extract_and_enqueue_zip(zip_path: Path, doc_type: str) -> List[Dict[str, Any]]:
    """Extract a ZIP archive and enqueue each supported document file found inside."""
    created: List[Dict[str, Any]] = []
    extract_dir = UPLOAD_DIR / f"zip_{uuid.uuid4()}"
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                member_name = Path(member.filename).name
                if not member_name or member_name.startswith("."):
                    continue
                ext = Path(member_name).suffix.lower()
                if ext not in _SUPPORTED_DOC_EXTENSIONS:
                    continue
                dest = extract_dir / f"{uuid.uuid4()}{ext}"
                with zf.open(member) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                doc_rec = _enqueue_file(dest, member_name, doc_type, move_src=True)
                created.append(doc_rec)
    finally:
        # Clean up the temporary extraction directory (files were moved out)
        try:
            shutil.rmtree(extract_dir)
        except Exception:
            pass
    return created


@app.post("/api/documents/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    doc_type: str = Form("auto"),
) -> Dict[str, Any]:
    created: List[Dict[str, Any]] = []
    for f in files:
        safe_name = Path(f.filename or "document.bin").name
        ext = Path(safe_name).suffix.lower() or ".bin"
        tmp_path = UPLOAD_DIR / f"tmp_{uuid.uuid4()}{ext}"
        with tmp_path.open("wb") as out:
            while chunk := await f.read(1024 * 1024):
                out.write(chunk)

        _validate_upload_file(tmp_path, safe_name)

        content_type = (f.content_type or "").lower()
        is_zip = ext == ".zip" or (
            content_type in ("application/zip", "application/x-zip-compressed")
        ) or (content_type == "application/octet-stream" and zipfile.is_zipfile(tmp_path))
        if is_zip:
            # ZIP archive — extract and enqueue each document inside
            zip_docs = _extract_and_enqueue_zip(tmp_path, doc_type)
            if not zip_docs:
                raise HTTPException(
                    status_code=400,
                    detail=f"ZIP file '{safe_name}' contains no supported documents "
                           f"({', '.join(sorted(_SUPPORTED_DOC_EXTENSIONS))}).",
                )
            created.extend(zip_docs)
            try:
                tmp_path.unlink()
            except Exception:
                pass
        else:
            doc_rec = _enqueue_file(
                tmp_path, safe_name, doc_type, f.content_type or "", move_src=True
            )
            created.append(doc_rec)
    return {"documents": created}


@app.post("/api/documents/ingest-paths")
def ingest_paths(payload: IngestPathsRequest) -> Dict[str, Any]:
    created: List[Dict[str, Any]] = []
    for p_str in payload.paths:
        p = Path(p_str)
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=400, detail=f"File not found: {p_str}")
        _validate_upload_file(p, p.name)
        if p.suffix.lower() == ".zip" or zipfile.is_zipfile(p):
            zip_docs = _extract_and_enqueue_zip(p, payload.doc_type)
            if not zip_docs:
                raise HTTPException(
                    status_code=400,
                    detail=f"ZIP file '{p.name}' contains no supported documents "
                           f"({', '.join(sorted(_SUPPORTED_DOC_EXTENSIONS))}).",
                )
            created.extend(zip_docs)
        else:
            created.append(_enqueue_file(p, p.name, payload.doc_type))
    return {"documents": created}


@app.get("/api/documents")
def list_documents() -> Dict[str, Any]:
    return {"documents": db.list_documents()}


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str) -> Dict[str, Any]:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    pages = db.list_pages_meta(doc_id)
    return {"document": doc, "pages": pages}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> Dict[str, Any]:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    stored = Path(doc["stored_path"])
    if stored.exists():
        try:
            stored.unlink()
        except Exception:
            pass
    for cache_file in CACHE_DIR.glob(f"{doc_id}_*"):
        try:
            cache_file.unlink()
        except Exception:
            pass
    db.delete_document(doc_id)
    return {"ok": True}


@app.get("/api/documents/{doc_id}/pages/{page_number}")
def get_page_detail(doc_id: str, page_number: int) -> Dict[str, Any]:
    page = db.get_page(doc_id, page_number)
    if not page:
        raise HTTPException(status_code=404, detail="Page not found")
    entities = db.list_entities(doc_id=doc_id, page_number=page_number)
    return {"page": page, "entities": entities}


@app.post("/api/documents/{doc_id}/pages/{page_number}/reocr")
def reocr_page(doc_id: str, page_number: int, payload: ReocrRequest) -> Dict[str, Any]:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    settings = db.get_settings()
    engine = payload.engine

    if engine == "cloud_ai" and not (settings.get("ai_api_key") or "").strip():
        raise HTTPException(
            status_code=400,
            detail="Cloud Vision AI API key is not configured. Open Engine Settings to add your Gemini or OpenAI key.",
        )

    stored = Path(doc["stored_path"])
    existing_page = db.get_page(doc_id, page_number)
    if existing_page and existing_page.get("image_path") and Path(existing_page["image_path"]).exists():
        page_data = ocr_engine.process_image_file(
            doc_id,
            page_number,
            Path(existing_page["image_path"]),
            settings,
            force_engine=engine,
            auto_orient=False,
        )
    elif _is_pdf_file(stored):
        pdf = fitz.open(str(stored))
        try:
            if pdf.needs_pass and not pdf.authenticate(""):
                raise HTTPException(status_code=400, detail="PDF is password-protected")
            if page_number < 1 or page_number > len(pdf):
                raise HTTPException(status_code=404, detail="Page number out of range")
            page_data = ocr_engine.process_pdf_page(
                doc_id, page_number, pdf[page_number - 1], settings, force_engine=engine
            )
        finally:
            pdf.close()
    else:
        page_data = ocr_engine.process_image_file(
            doc_id, page_number, stored, settings, force_engine=engine
        )

    db.upsert_page(page_data)
    prev_ents = db.list_entities(doc_id=doc_id, page_number=page_number)
    db.delete_page_entities(doc_id, page_number)
    doc_type = doc.get("doc_type") or "other"
    if doc_type in ("auto", "other", "") or not prev_ents:
        doc_type = classify_document(page_data.get("raw_text", ""), doc["filename"])
        db.update_document_progress(doc_id, doc_type=doc_type)

    ents = extract_entities_from_page(page_data, doc_type)
    if ents:
        db.insert_entities_batch(ents)

    return {"page": page_data, "entities": ents}


@app.post("/api/documents/{doc_id}/pages/{page_number}/rotate")
def rotate_and_rescan_page(
    doc_id: str, page_number: int, payload: RotatePageRequest
) -> Dict[str, Any]:
    import numpy as np

    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    angle = int(payload.angle) % 360
    if angle not in (90, 180, 270):
        raise HTTPException(status_code=400, detail="Angle must be 90, 180, or 270")

    page_meta = db.get_page(doc_id, page_number)
    # Load current upright/original raster (not enhanced, so rotation stacks cleanly)
    raw_bytes = _render_page_image_bytes(doc, page_meta, page_number, "original", 210)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=500, detail="Failed to decode page image for rotation")

    rotated = rotate_right_angle(bgr, angle)
    orig_out = CACHE_DIR / f"{doc_id}_p{page_number}_orig.png"
    save_bgr(rotated, orig_out)

    # Clear stale enhanced cache so new orientation gets fresh enhancement
    enh_out = CACHE_DIR / f"{doc_id}_p{page_number}_enh.png"
    if enh_out.exists():
        try:
            enh_out.unlink()
        except Exception:
            pass

    settings = db.get_settings()
    page_data = ocr_engine.process_image_file(
        doc_id, page_number, orig_out, settings, force_engine="auto", auto_orient=False
    )
    db.upsert_page(page_data)

    prev_ents = db.list_entities(doc_id=doc_id, page_number=page_number)
    db.delete_page_entities(doc_id, page_number)
    doc_type = doc.get("doc_type") or "other"
    if doc_type in ("auto", "other", "") or not prev_ents:
        doc_type = classify_document(page_data.get("raw_text", ""), doc["filename"])
        db.update_document_progress(doc_id, doc_type=doc_type)

    ents = extract_entities_from_page(page_data, doc_type)
    if ents:
        db.insert_entities_batch(ents)

    return {"page": page_data, "entities": ents}


@app.get("/api/documents/{doc_id}/sheet")
def get_document_clean_sheet(
    doc_id: str,
    page_from: int = Query(1, ge=1),
    page_to: int = Query(50, ge=1),
    q: Optional[str] = Query(None),
) -> Dict[str, Any]:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    pages = db.get_pages_sheet(doc_id, page_from=page_from, page_to=page_to, search=q)
    return {
        "document": doc,
        "page_from": page_from,
        "page_to": page_to,
        "total_pages": doc.get("total_pages", 0),
        "pages": pages,
    }


@app.put("/api/documents/{doc_id}/pages/{page_number}/text")
def save_page_clean_text(
    doc_id: str, page_number: int, payload: UpdatePageTextRequest
) -> Dict[str, Any]:
    updated = db.update_page_text(doc_id, page_number, payload.raw_text)
    if not updated:
        raise HTTPException(status_code=404, detail="Page not found")
    return {"page": updated}


@app.get("/api/documents/{doc_id}/sheet/export")
def export_document_clean_sheet(
    doc_id: str,
    fmt: str = Query("txt"),
) -> StreamingResponse:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    total = max(1, int(doc.get("total_pages") or 1))
    pages = db.get_pages_sheet(doc_id, page_from=1, page_to=total)
    stem = Path(doc["filename"]).stem

    if fmt == "pdf":
        out_pdf = fitz.open()
        for pg in pages:
            page_w, page_h = 595.0, 842.0
            new_pg = out_pdf.new_page(width=page_w, height=page_h)
            # Pure white background
            new_pg.draw_rect(fitz.Rect(0, 0, page_w, page_h), color=None, fill=(1, 1, 1))
            lines = pg.get("lines") or []
            if not lines and pg.get("raw_text"):
                lines = [
                    {"text": t, "bbox": {"x": 0.07, "y": 0.06 + i * 0.028, "w": 0.86, "h": 0.022}}
                    for i, t in enumerate(pg["raw_text"].splitlines())
                    if t.strip()
                ]
            y_cursor = 48.0
            for ln in lines:
                txt = (ln.get("text") or "").strip()
                if not txt:
                    continue
                if y_cursor > page_h - 48.0:
                    new_pg = out_pdf.new_page(width=page_w, height=page_h)
                    new_pg.draw_rect(fitz.Rect(0, 0, page_w, page_h), color=None, fill=(1, 1, 1))
                    y_cursor = 48.0
                # Wrap long lines cleanly within page margins
                rect = fitz.Rect(46.0, y_cursor, page_w - 46.0, page_h - 36.0)
                used = new_pg.insert_textbox(
                    rect,
                    txt,
                    fontsize=11,
                    fontname="helv",
                    color=(0.06, 0.09, 0.16),
                )
                # Estimate lines consumed from textbox return / length
                est_lines = max(1, (len(txt) // 78) + 1)
                y_cursor += max(17.0, est_lines * 15.0)
        pdf_bytes = out_pdf.tobytes()
        out_pdf.close()
        return StreamingResponse(
            iter([pdf_bytes]),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{stem}_clear_white.pdf"'},
        )

    if fmt == "json":
        stored_path = Path(doc.get("stored_path", ""))
        file_size_bytes = stored_path.stat().st_size if stored_path.exists() else 0
        summary = doc.get("summary") or {}
        export_obj: Dict[str, Any] = {
            "export_metadata": {
                "exported_at": _now_iso(),
                "export_format_version": "1.0",
                "app": "TaxLens OCR",
            },
            "source_document": {
                "id": doc["id"],
                "filename": doc["filename"],
                "doc_type": doc.get("doc_type", "other"),
                "mime_type": doc.get("mime_type", ""),
                "file_hash_sha256_prefix": doc.get("file_hash", ""),
                "file_size_bytes": file_size_bytes,
                "total_pages": doc.get("total_pages", 0),
                "status": doc.get("status", ""),
                "created_at": doc.get("created_at", ""),
                "processing_summary": {
                    "digital_pages": summary.get("digital_pages", 0),
                    "ocr_pages": summary.get("ocr_pages", 0),
                    "enhanced_pages": summary.get("enhanced_pages", 0),
                    "ai_fallback_pages": summary.get("ai_fallback_pages", 0),
                    "avg_confidence": summary.get("avg_confidence", 0),
                    "total_entities": summary.get("total_entities", 0),
                    "ingest_seconds": summary.get("ingest_seconds", 0),
                },
            },
            "extracted_text": {
                "total_pages": len(pages),
                "pages": [],
            },
        }
        for pg in pages:
            lines = pg.get("lines") or []
            if not lines and pg.get("raw_text"):
                lines = [
                    {"text": ln, "confidence": pg.get("mean_confidence", 1.0)}
                    for ln in pg["raw_text"].splitlines()
                ]
            page_obj: Dict[str, Any] = {
                "page_number": pg["page_number"],
                "metadata": {
                    "mode": pg.get("mode", ""),
                    "mean_confidence": round(float(pg.get("mean_confidence") or 0), 4),
                    "enhanced_used": bool(pg.get("enhanced_used")),
                    "ai_fallback_used": bool(pg.get("ai_fallback_used")),
                    "blur_score": round(float(pg.get("blur_score") or 0), 3),
                    "skew_angle": round(float(pg.get("skew_angle") or 0), 3),
                    "width_px": pg.get("width", 0),
                    "height_px": pg.get("height", 0),
                },
                "raw_text": pg.get("raw_text", ""),
                "lines": [
                    {
                        "line": i + 1,
                        "text": ln.get("text", ""),
                        "confidence": round(float(ln.get("confidence", 1.0)), 4),
                        "bbox": ln.get("bbox"),
                    }
                    for i, ln in enumerate(lines)
                ],
            }
            export_obj["extracted_text"]["pages"].append(page_obj)

        json_bytes = json.dumps(export_obj, ensure_ascii=False, indent=2).encode("utf-8")
        return StreamingResponse(
            iter([json_bytes]),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{stem}_extracted.json"'},
        )

    parts = [f"DOCUMENT: {doc['filename']} ({doc.get('doc_type', 'other')})\n"]
    for pg in pages:
        parts.append(
            f"\n=== PAGE {pg['page_number']} | {pg.get('mode', '')} | Conf {round(float(pg.get('mean_confidence', 0))*100)}% ===\n"
        )
        parts.append((pg.get("raw_text") or "").strip() + "\n")
    txt_out = "\n".join(parts)
    return StreamingResponse(
        iter([txt_out]),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}_clean_sheet.txt"'},
    )


def _render_page_image_bytes(
    doc: Dict[str, Any], page_meta: Optional[Dict[str, Any]], page_number: int, variant: str, dpi: int
) -> bytes:
    stored = Path(doc["stored_path"])
    if variant in ("auto", "enhanced") and page_meta and page_meta.get("enhanced_image_path"):
        enh_path = Path(page_meta["enhanced_image_path"])
        if enh_path.exists():
            return enh_path.read_bytes()

    if page_meta and page_meta.get("image_path"):
        img_path = Path(page_meta["image_path"])
        if img_path.exists():
            return img_path.read_bytes()

    if _is_pdf_file(stored):
        pdf = fitz.open(str(stored))
        try:
            if pdf.needs_pass and not pdf.authenticate(""):
                raise HTTPException(status_code=400, detail="PDF is password-protected")
            if page_number < 1 or page_number > len(pdf):
                raise HTTPException(status_code=404, detail="Page number out of range")
            zoom = max(72, min(280, dpi)) / 72.0
            pix = pdf[page_number - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            return pix.tobytes("png")
        finally:
            pdf.close()

    bgr, _ = load_upright_bgr(stored)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode image")
    return buf.tobytes()


@app.get("/api/documents/{doc_id}/pages/{page_number}/image")
def get_page_image(
    doc_id: str,
    page_number: int,
    variant: str = Query("auto"),
    dpi: int = Query(170),
) -> Response:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    page_meta = db.get_page(doc_id, page_number)
    png_bytes = _render_page_image_bytes(doc, page_meta, page_number, variant, dpi)
    return Response(content=png_bytes, media_type="image/png")


@app.get("/api/entities")
def list_entities(
    doc_id: Optional[str] = Query(None),
    page_number: Optional[int] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(2000),
) -> Dict[str, Any]:
    return {
        "entities": db.list_entities(
            doc_id=doc_id, page_number=page_number, search=search, limit=limit
        )
    }


def _crop_bbox_png(
    doc: Dict[str, Any],
    page_meta: Optional[Dict[str, Any]],
    page_number: int,
    bbox: Optional[Dict[str, Any]],
) -> bytes:
    import numpy as np

    png_bytes = _render_page_image_bytes(doc, page_meta, page_number, "auto", 900)
    if not bbox or not bbox.get("w"):
        return png_bytes
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return png_bytes

    h, w = img.shape[:2]
    bx = max(0.0, min(1.0, float(bbox["x"])))
    by = max(0.0, min(1.0, float(bbox["y"])))
    bw = max(0.005, min(1.0 - bx, float(bbox["w"])))
    bh = max(0.005, min(1.0 - by, float(bbox["h"])))

    pad_x = max(0.015, bw * 0.5)
    pad_y = max(0.012, bh * 0.8)
    x0 = max(0, int((bx - pad_x) * w))
    y0 = max(0, int((by - pad_y) * h))
    x1 = min(w, int((bx + bw + pad_x) * w))
    y1 = min(h, int((by + bh + pad_y) * h))

    crop = img[y0:y1, x0:x1].copy()
    rx0 = max(0, int(bx * w) - x0)
    ry0 = max(0, int(by * h) - y0)
    rx1 = min(crop.shape[1] - 1, int((bx + bw) * w) - x0)
    ry1 = min(crop.shape[0] - 1, int((by + bh) * h) - y0)
    cv2.rectangle(crop, (rx0, ry0), (rx1, ry1), (20, 120, 255), 2)

    ok, out = cv2.imencode(".png", crop)
    return out.tobytes() if ok else png_bytes


@app.get("/api/documents/{doc_id}/pages/{page_number}/crop")
def get_page_bbox_crop(
    doc_id: str,
    page_number: int,
    x: float = Query(..., ge=0.0, le=1.0),
    y: float = Query(..., ge=0.0, le=1.0),
    w: float = Query(..., gt=0.0, le=1.0),
    h: float = Query(..., gt=0.0, le=1.0),
) -> Response:
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    page_meta = db.get_page(doc_id, page_number)
    cropped = _crop_bbox_png(doc, page_meta, page_number, {"x": x, "y": y, "w": w, "h": h})
    return Response(content=cropped, media_type="image/png")


@app.get("/api/entities/{entity_id}/crop")
def get_entity_crop(
    entity_id: str,
    field: Optional[str] = Query(None),
) -> Response:
    ent = db.get_entity(entity_id)
    if not ent:
        raise HTTPException(status_code=404, detail="Entity not found")
    doc = db.get_document(ent["doc_id"])
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    page_meta = db.get_page(ent["doc_id"], ent["page_number"])
    bbox = (
        (ent.get("field_bboxes") or {}).get(field)
        if field and (ent.get("field_bboxes") or {}).get(field)
        else ent.get("bbox")
    )
    cropped = _crop_bbox_png(doc, page_meta, ent["page_number"], bbox)
    return Response(content=cropped, media_type="image/png")


@app.get("/api/search")
def search_pages(
    q: str = Query(""),
    doc_id: Optional[str] = Query(None),
    limit: int = Query(100),
) -> Dict[str, Any]:
    return {"results": db.search_text(q, doc_id=doc_id, limit=limit)}


@app.post("/api/reconcile")
def create_reconciliation(payload: ReconcileRequest) -> Dict[str, Any]:
    src_doc = db.get_document(payload.source_doc_id)
    tgt_doc = db.get_document(payload.target_doc_id)
    if not src_doc or not tgt_doc:
        raise HTTPException(status_code=404, detail="Source or target document not found")

    src_entities = db.list_entities(doc_id=payload.source_doc_id, limit=10000)
    tgt_entities = db.list_entities(doc_id=payload.target_doc_id, limit=10000)

    items, stats = reconcile_entities(src_entities, tgt_entities)
    recon_id = str(uuid.uuid4())
    recon_name = payload.name or f"{src_doc['filename']} vs {tgt_doc['filename']}"
    recon = {
        "id": recon_id,
        "name": recon_name,
        "source_doc_id": payload.source_doc_id,
        "target_doc_id": payload.target_doc_id,
        "stats": stats,
        "created_at": _now_iso(),
    }
    db.save_reconciliation(recon, items)
    return {"reconciliation": db.get_reconciliation(recon_id)}


@app.get("/api/reconciliations")
def list_reconciliations() -> Dict[str, Any]:
    return {"reconciliations": db.list_reconciliations()}


@app.get("/api/reconciliations/{recon_id}")
def get_reconciliation(recon_id: str) -> Dict[str, Any]:
    rec = db.get_reconciliation(recon_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Reconciliation not found")
    return {"reconciliation": rec}


@app.get("/api/reconciliations/{recon_id}/export")
def export_reconciliation_csv(recon_id: str) -> StreamingResponse:
    rec = db.get_reconciliation(recon_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Reconciliation not found")

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Status",
            "Match Score",
            "Amount Diff",
            "Source Doc",
            "Source Page",
            "Source Party",
            "Source Ref",
            "Source Tax ID",
            "Source Date",
            "Source Amount",
            "Target Doc",
            "Target Page",
            "Target Party",
            "Target Ref",
            "Target Tax ID",
            "Target Date",
            "Target Amount",
            "Match Reasons",
        ]
    )
    for it in rec["items"]:
        s = it.get("source_entity") or {}
        t = it.get("target_entity") or {}
        writer.writerow(
            [
                it["match_status"],
                it["match_score"],
                it["amount_diff"],
                s.get("doc_filename", ""),
                s.get("page_number", ""),
                s.get("party_name", ""),
                s.get("ref_number", ""),
                s.get("gstin") or s.get("pan") or s.get("tan") or "",
                s.get("doc_date", ""),
                s.get("total_amount", ""),
                t.get("doc_filename", ""),
                t.get("page_number", ""),
                t.get("party_name", ""),
                t.get("ref_number", ""),
                t.get("gstin") or t.get("pan") or t.get("tan") or "",
                t.get("doc_date", ""),
                t.get("total_amount", ""),
                "; ".join(it.get("match_reasons", [])),
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="reconciliation_{recon_id[:8]}.csv"'},
    )


@app.post("/api/demo/seed")
def seed_sample_tax_pack() -> Dict[str, Any]:
    samples = generate_sample_tax_pack(DATA_DIR / "samples")
    created: List[Dict[str, Any]] = []
    for path, dtype in samples:
        created.append(_enqueue_file(path, path.name, dtype))
    return {"documents": created}
