import sys
import time
from pathlib import Path

import pymupdf as fitz
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from db import Database
from matcher import reconcile_entities
from ocr_engine import HybridOcrEngine, VisionOcrClient
from sample_generator import generate_sample_tax_pack
from tax_parser import extract_entities_from_page


def test_blurry_scanned_bill_ocr_and_field_bboxes(tmp_path: Path):
    samples = generate_sample_tax_pack(tmp_path / "samples")
    bill_path = [p for p, dt in samples if dt == "invoice"][0]

    vision = VisionOcrClient(BACKEND_DIR / "bin" / "vision_ocr")
    assert vision.available(), "Swift vision_ocr binary must be compiled"
    engine = HybridOcrEngine(vision, tmp_path / "cache")

    try:
        settings = {
            "hybrid_ai_enabled": False,
            "blur_threshold": 110.0,
            "confidence_threshold": 0.75,
        }
        page_data = engine.process_image_file("doc_bill", 1, bill_path, settings)
        assert page_data["raw_text"]
        assert page_data["mean_confidence"] > 0.4
        assert page_data["enhanced_used"] is True

        entities = extract_entities_from_page(page_data, "invoice")
        assert len(entities) >= 1
        ent = entities[0]
        assert ent["gstin"] == "27AABCK9123M1Z5"
        assert ent["ref_number"] == "INV-2025-209"
        assert ent["taxable_amount"] == 15000.0
        assert ent["tax_amount"] == 2700.0
        assert ent["total_amount"] == 17700.0
        fb = ent["field_bboxes"]
        assert "total_amount" in fb and fb["total_amount"]["w"] > 0
        assert "gstin" in fb and fb["gstin"]["w"] > 0
        assert "ref_number" in fb and fb["ref_number"]["w"] > 0
    finally:
        vision.close()


def test_reconciliation_26as_vs_ledger(tmp_path: Path):
    samples = generate_sample_tax_pack(tmp_path / "samples")
    p26 = [p for p, dt in samples if dt == "form_26as"][0]
    pled = [p for p, dt in samples if dt == "ledger"][0]

    vision = VisionOcrClient(BACKEND_DIR / "bin" / "vision_ocr")
    engine = HybridOcrEngine(vision, tmp_path / "cache")
    settings = {"hybrid_ai_enabled": False, "blur_threshold": 110.0, "confidence_threshold": 0.75}

    def ingest_pdf(doc_id: str, path: Path, dtype: str):
        all_ents = []
        pdf = fitz.open(str(path))
        try:
            for idx in range(len(pdf)):
                pd = engine.process_pdf_page(doc_id, idx + 1, pdf[idx], settings)
                all_ents.extend(extract_entities_from_page(pd, dtype))
        finally:
            pdf.close()
        return all_ents

    try:
        ents_26as = ingest_pdf("doc_26as", p26, "form_26as")
        ents_ledger = ingest_pdf("doc_ledger", pled, "ledger")
        assert len(ents_26as) == 5
        assert len(ents_ledger) == 5

        items, stats = reconcile_entities(ents_26as, ents_ledger)
        assert stats["exact_match"] >= 2
        assert stats["amount_mismatch"] == 1
        assert stats["missing_in_target"] == 2
        assert stats["missing_in_source"] == 2

        mismatch_items = [it for it in items if it["match_status"] == "amount_mismatch"]
        assert len(mismatch_items) == 1
        assert abs(mismatch_items[0]["amount_diff"] - 12000.0) <= 1.0
    finally:
        vision.close()


def test_1000_page_pdf_streaming_and_search(tmp_path: Path):
    big_pdf = tmp_path / "audit_1000_pages.pdf"
    doc = fitz.open()
    for i in range(1, 1001):
        pg = doc.new_page(width=595, height=842)
        amt = 10000 + i
        pg.insert_text(
            (40, 60),
            f"AUDIT VOUCHER PAGE {i}  GSTIN 27AABCU9603R1ZM  INV-2025-{i:04d}  14/02/2025  {amt:,.2f}",
            fontsize=10,
        )
    doc.save(str(big_pdf))
    doc.close()

    db = Database(tmp_path / "test.db")
    db.insert_document(
        {
            "id": "doc_1000",
            "filename": "audit_1000_pages.pdf",
            "stored_path": str(big_pdf),
            "doc_type": "ledger",
            "total_pages": 1000,
            "processed_pages": 0,
            "status": "processing",
            "created_at": "2026-12-07T00:00:00Z",
        }
    )
    vision = VisionOcrClient(BACKEND_DIR / "bin" / "vision_ocr")
    engine = HybridOcrEngine(vision, tmp_path / "cache")
    settings = db.get_settings()

    t0 = time.perf_counter()
    pdf = fitz.open(str(big_pdf))
    batch_ents = []
    try:
        for i in range(len(pdf)):
            pd = engine.process_pdf_page("doc_1000", i + 1, pdf[i], settings)
            db.upsert_page(pd)
            batch_ents.extend(extract_entities_from_page(pd, "ledger"))
            if len(batch_ents) >= 100:
                db.insert_entities_batch(batch_ents)
                batch_ents.clear()
        if batch_ents:
            db.insert_entities_batch(batch_ents)
    finally:
        pdf.close()
        vision.close()
    elapsed = time.perf_counter() - t0

    # Ensure 1000 digital pages finished rapidly without choking 8 GB RAM
    assert elapsed < 35.0
    db.update_document_progress("doc_1000", processed_pages=1000, status="ready")
    hits = db.search_text("INV-2025-0847", doc_id="doc_1000")
    assert len(hits) == 1
    assert hits[0]["page_number"] == 847

    ent_847 = db.list_entities(doc_id="doc_1000", page_number=847)
    assert len(ent_847) == 1
    assert ent_847[0]["total_amount"] == 10847.0


def test_api_seed_and_reconcile(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TAXLENS_DATA_DIR", str(tmp_path / "api_data"))
    # Import main cleanly with patched data dir
    import importlib
    import main as backend_main

    importlib.reload(backend_main)
    client = TestClient(backend_main.app)

    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["ok"] is True

    seeded = client.post("/api/demo/seed").json()["documents"]
    assert len(seeded) == 3

    # Wait up to 20s for background OCR ingestion of all 3 docs
    deadline = time.time() + 20.0
    docs = []
    while time.time() < deadline:
        docs = client.get("/api/documents").json()["documents"]
        if all(d["status"] == "ready" for d in docs):
            break
        time.sleep(0.3)

    assert all(d["status"] == "ready" for d in docs), f"Docs stuck: {docs}"

    doc_26as = [d for d in docs if "26AS" in d["filename"]][0]
    doc_ledger = [d for d in docs if "Ledger" in d["filename"]][0]
    doc_bill = [d for d in docs if "Bill" in d["filename"]][0]

    rec_resp = client.post(
        "/api/reconcile",
        json={"source_doc_id": doc_26as["id"], "target_doc_id": doc_ledger["id"]},
    )
    assert rec_resp.status_code == 200
    recon = rec_resp.json()["reconciliation"]
    assert recon["stats"]["amount_mismatch"] == 1

    # Verify crop endpoint for blurry scanned bill entity
    bill_ents = client.get(f"/api/entities?doc_id={doc_bill['id']}").json()["entities"]
    assert len(bill_ents) >= 1
    crop_resp = client.get(f"/api/entities/{bill_ents[0]['id']}/crop?field=total_amount")
    assert crop_resp.status_code == 200
    assert crop_resp.headers["content-type"] == "image/png"

    csv_resp = client.get(f"/api/reconciliations/{recon['id']}/export")
    assert csv_resp.status_code == 200
    assert "amount_mismatch" in csv_resp.text


def test_handwritten_blurry_voucher_ocr(tmp_path: Path):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1050, 950), (240, 234, 218))
    draw = ImageDraw.Draw(img)
    font_path = Path("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf")
    f_lg = ImageFont.truetype(str(font_path), 40) if font_path.exists() else ImageFont.load_default()
    f_md = ImageFont.truetype(str(font_path), 32) if font_path.exists() else ImageFont.load_default()

    draw.text((80, 75), "Patel Transport Co", fill=(32, 48, 115), font=f_lg)
    draw.text((80, 145), "PAN: AABCP7788K", fill=(32, 48, 115), font=f_md)
    draw.text((80, 210), "Bill No: BILL-2025-44", fill=(32, 48, 115), font=f_md)
    draw.text((80, 275), "Date: 22/02/2025", fill=(32, 48, 115), font=f_md)
    draw.text((80, 360), "Freight Charges    Rs. 24,500.00", fill=(32, 48, 115), font=f_md)
    draw.text((80, 440), "Grand Total:       Rs. 24,500.00", fill=(32, 48, 115), font=f_lg)

    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    arr = cv2.GaussianBlur(arr, (5, 5), 1.15)
    h, w = arr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 1.8, 1.0)
    arr = cv2.warpAffine(arr, mat, (w, h), borderValue=(228, 222, 206))

    hw_path = tmp_path / "handwritten_voucher.png"
    cv2.imwrite(str(hw_path), arr)

    vision = VisionOcrClient(BACKEND_DIR / "bin" / "vision_ocr")
    engine = HybridOcrEngine(vision, tmp_path / "cache")
    try:
        pd = engine.process_image_file(
            "doc_hw",
            1,
            hw_path,
            {"hybrid_ai_enabled": False, "blur_threshold": 110.0, "confidence_threshold": 0.75},
        )
        assert pd["raw_text"], "Handwritten OCR produced empty text"
        ents = extract_entities_from_page(pd, "invoice")
        assert len(ents) >= 1
        ent = ents[0]
        assert ent["total_amount"] == 24500.0
        assert ent["pan"] == "AABCP7788K"
        assert "44" in ent["ref_number"]
        assert "total_amount" in ent["field_bboxes"]
    finally:
        vision.close()


def test_classify_word_boundary_and_general_notes_fallback(tmp_path: Path):
    from tax_parser import classify_document

    # Ensure substrings like "raised" or "praise" do NOT trigger "ais"
    assert classify_document("Self actualizing people raised their values", "Bad Handwriting.png") == "other"
    assert classify_document("Annual Information Statement (AIS) SFT-001", "stmt.pdf") == "ais"

    page_data = {
        "doc_id": "doc_notes",
        "page_number": 1,
        "mode": "local_vlm",
        "lines": [
            {
                "text": "14 B-values: truth, goodness, beauty, wholeness",
                "confidence": 0.90,
                "bbox": {"x": 0.1, "y": 0.2, "w": 0.7, "h": 0.04},
                "words": [],
            },
            {
                "text": "Problem centering - centered on tasks outside self",
                "confidence": 0.90,
                "bbox": {"x": 0.1, "y": 0.3, "w": 0.7, "h": 0.04},
                "words": [],
            },
        ],
    }
    ents = extract_entities_from_page(page_data, "other")
    assert len(ents) == 2
    assert ents[0]["category"] == "general_field"
    assert ents[0]["bbox"]["y"] == 0.2


def test_reocr_endpoint_with_local_vlm(tmp_path: Path, monkeypatch):
    import importlib
    import numpy as np
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    monkeypatch.setenv("TAXLENS_DATA_DIR", str(tmp_path / "vlm_api_data"))
    import main as backend_main
    importlib.reload(backend_main)
    client = TestClient(backend_main.app)

    # Create ruled notebook cursive page
    img = Image.new("RGB", (980, 620), (242, 236, 220))
    draw = ImageDraw.Draw(img)
    for y in range(80, 560, 65):
        draw.line([(40, y), (940, y)], fill=(180, 198, 224), width=2)
    f_cur = ImageFont.truetype("/System/Library/Fonts/Supplemental/SnellRoundhand.ttc", 38)
    draw.text((80, 95), "Self actualizing people - free from psychopathology", fill=(28, 42, 95), font=f_cur)
    draw.text((80, 165), "14 B-values: truth, goodness, beauty, wholeness", fill=(28, 42, 95), font=f_cur)

    hw_img = tmp_path / "cursive_notes.png"
    cv2.imwrite(str(hw_img), cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))

    resp = client.post(
        "/api/documents/ingest-paths",
        json={"paths": [str(hw_img)], "doc_type": "other"},
    )
    assert resp.status_code == 200
    doc_id = resp.json()["documents"][0]["id"]

    deadline = time.time() + 25.0
    while time.time() < deadline:
        d = client.get(f"/api/documents/{doc_id}").json()["document"]
        if d["status"] == "ready":
            break
        time.sleep(0.3)

    reocr = client.post(
        f"/api/documents/{doc_id}/pages/1/reocr",
        json={"engine": "local_vlm"},
    )
    assert reocr.status_code == 200
    data = reocr.json()
    assert data["page"]["mode"] == "local_vlm"
    assert "psychopathology" in data["page"]["raw_text"].lower() or "truth" in data["page"]["raw_text"].lower()
    assert len(data["entities"]) >= 1


def test_pdf_upload_edge_cases(tmp_path: Path, monkeypatch):
    import importlib

    monkeypatch.setenv("TAXLENS_DATA_DIR", str(tmp_path / "pdf_edge_data"))
    import main as backend_main
    importlib.reload(backend_main)
    client = TestClient(backend_main.app)

    # 1. Multipart PDF upload with uppercase .PDF extension and scanned image page
    scanned_pdf = tmp_path / "UPPERCASE_SCAN.PDF"
    doc = fitz.open()
    pg = doc.new_page(width=2600, height=3400)  # Large page dimensions to verify zoom capping
    pg.insert_text(
        (80, 120),
        "TAX INVOICE INV-2025-555  GSTIN 27AABCU9603R1ZM  Date: 20/02/2025  Total: Rs. 55,000.00",
        fontsize=28,
    )
    doc.save(str(scanned_pdf))
    doc.close()

    with scanned_pdf.open("rb") as f:
        up = client.post(
            "/api/documents/upload",
            files={"files": ("UPPERCASE_SCAN.PDF", f, "application/pdf")},
            data={"doc_type": "auto"},
        )
    assert up.status_code == 200
    doc_id = up.json()["documents"][0]["id"]

    # 2. Password-protected PDF should report a clean failed error_message instead of crashing
    locked_pdf = tmp_path / "locked.pdf"
    ldoc = fitz.open()
    lpg = ldoc.new_page()
    lpg.insert_text((50, 50), "Secret tax data")
    ldoc.save(str(locked_pdf), encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="secret123", owner_pw="owner123")
    ldoc.close()

    with locked_pdf.open("rb") as lf:
        up2 = client.post(
            "/api/documents/upload",
            files={"files": ("locked.pdf", lf, "application/pdf")},
            data={"doc_type": "auto"},
        )
    assert up2.status_code == 200
    locked_id = up2.json()["documents"][0]["id"]

    deadline = time.time() + 15.0
    d1 = d2 = None
    while time.time() < deadline:
        d1 = client.get(f"/api/documents/{doc_id}").json()["document"]
        d2 = client.get(f"/api/documents/{locked_id}").json()["document"]
        if d1["status"] == "ready" and d2["status"] == "failed":
            break
        time.sleep(0.2)

    assert d1["status"] == "ready"
    assert d1["entity_count"] >= 1
    assert d2["status"] == "failed"
    assert "password-protected" in d2["error_message"]

    # 3. Clean Text Sheet, inline edit, and TXT/CSV export
    sheet_resp = client.get(f"/api/documents/{doc_id}/sheet?page_from=1&page_to=5")
    assert sheet_resp.status_code == 200
    sheet_pages = sheet_resp.json()["pages"]
    assert len(sheet_pages) == 1
    assert "INV-2025-555" in sheet_pages[0]["raw_text"]

    edit_resp = client.put(
        f"/api/documents/{doc_id}/pages/1/text",
        json={"raw_text": "TAX INVOICE INV-2025-555\nVerified Total Rs. 55,000.00"},
    )
    assert edit_resp.status_code == 200
    assert "Verified Total" in edit_resp.json()["page"]["raw_text"]

    txt_exp = client.get(f"/api/documents/{doc_id}/sheet/export?fmt=txt")
    assert txt_exp.status_code == 200 and "Verified Total" in txt_exp.text
    csv_exp = client.get(f"/api/documents/{doc_id}/sheet/export?fmt=csv")
    assert csv_exp.status_code == 200 and "INV-2025-555" in csv_exp.text
    pdf_exp = client.get(f"/api/documents/{doc_id}/sheet/export?fmt=pdf")
    assert pdf_exp.status_code == 200 and pdf_exp.content.startswith(b"%PDF-")


def test_three_amounts_row_tuple_unpack_regression():
    # Regression test for row with 3+ amounts where mid_sum != total - taxable
    page_data = {
        "doc_id": "doc_reg",
        "page_number": 1,
        "mode": "digital_pdf",
        "lines": [
            {
                "text": "Q.68  10/01/2026  Score 1,200.00  Penalty 150.00  Net 9,500.00",
                "confidence": 0.99,
                "bbox": {"x": 0.05, "y": 0.1, "w": 0.85, "h": 0.03},
                "words": [
                    {"text": "1,200.00", "bbox": {"x": 0.3, "y": 0.1, "w": 0.1, "h": 0.03}},
                    {"text": "150.00", "bbox": {"x": 0.5, "y": 0.1, "w": 0.1, "h": 0.03}},
                    {"text": "9,500.00", "bbox": {"x": 0.7, "y": 0.1, "w": 0.1, "h": 0.03}},
                ],
            }
        ],
    }
    ents = extract_entities_from_page(page_data, "other")
    assert len(ents) == 1
    assert ents[0]["tax_amount"] == 150.0
    assert ents[0]["total_amount"] == 9500.0
    assert "tax_amount" in ents[0]["field_bboxes"]


def test_auto_rotate_turned_upload_and_word_crop(tmp_path: Path, monkeypatch):
    import importlib
    import cv2

    monkeypatch.setenv("TAXLENS_DATA_DIR", str(tmp_path / "rot_data"))
    import main as backend_main
    importlib.reload(backend_main)
    client = TestClient(backend_main.app)

    samples = generate_sample_tax_pack(tmp_path / "samples")
    bill_path = [p for p, dt in samples if dt == "invoice"][0]

    # Save a 90-deg clockwise turned (sideways) copy without EXIF metadata
    orig_bgr = cv2.imread(str(bill_path))
    turned_bgr = cv2.rotate(orig_bgr, cv2.ROTATE_90_CLOCKWISE)
    turned_path = tmp_path / "turned_90cw_bill.png"
    cv2.imwrite(str(turned_path), turned_bgr)

    resp = client.post(
        "/api/documents/ingest-paths",
        json={"paths": [str(turned_path)], "doc_type": "invoice"},
    )
    assert resp.status_code == 200
    doc_id = resp.json()["documents"][0]["id"]

    deadline = time.time() + 25.0
    doc_state = None
    while time.time() < deadline:
        doc_state = client.get(f"/api/documents/{doc_id}").json()["document"]
        if doc_state["status"] in ("ready", "failed"):
            break
        time.sleep(0.25)

    assert doc_state["status"] == "ready"
    sheet = client.get(f"/api/documents/{doc_id}/sheet?page_from=1&page_to=1").json()
    pg = sheet["pages"][0]
    assert "kiran" in pg["raw_text"].lower() or "17,700" in pg["raw_text"]
    assert len(pg["lines"]) > 0 and len(pg["lines"][0]["words"]) > 0

    # Verify word-level crop endpoint works
    wb = pg["lines"][0]["words"][0]["bbox"]
    crop_r = client.get(
        f"/api/documents/{doc_id}/pages/1/crop",
        params={"x": wb["x"], "y": wb["y"], "w": wb["w"], "h": wb["h"]},
    )
    assert crop_r.status_code == 200
    assert crop_r.headers["content-type"] == "image/png"

    # Verify manual rotate endpoint rotates and re-scans cleanly
    rot_r = client.post(f"/api/documents/{doc_id}/pages/1/rotate", json={"angle": 90})
    assert rot_r.status_code == 200
    assert rot_r.json()["page"]["width"] > 0

    # Verify 180-deg upside-down auto-rotation before scanning
    upside_bgr = cv2.rotate(orig_bgr, cv2.ROTATE_180)
    upside_path = tmp_path / "upside_180_bill.png"
    cv2.imwrite(str(upside_path), upside_bgr)
    resp2 = client.post(
        "/api/documents/ingest-paths",
        json={"paths": [str(upside_path)], "doc_type": "invoice"},
    )
    doc_id2 = resp2.json()["documents"][0]["id"]
    deadline2 = time.time() + 25.0
    doc2 = None
    while time.time() < deadline2:
        doc2 = client.get(f"/api/documents/{doc_id2}").json()["document"]
        if doc2["status"] in ("ready", "failed"):
            break
        time.sleep(0.25)
    assert doc2["status"] == "ready"
    sheet2 = client.get(f"/api/documents/{doc_id2}/sheet?page_from=1&page_to=1").json()
    assert "kiran" in sheet2["pages"][0]["raw_text"].lower() or "17,700" in sheet2["pages"][0]["raw_text"]


def test_pdf_cropbox_offset_and_monotonic_vlm_words():
    from local_vlm import LocalVlmOcr
    from ocr_engine import extract_digital_pdf_page

    # 1. Verify digital PDF with non-zero CropBox normalizes into [0..1] accurately
    doc = fitz.open()
    pg = doc.new_page(width=600, height=800)
    pg.set_cropbox(fitz.Rect(100, 100, 500, 700))
    pg.insert_text((50, 50), "OFFSET_WORD_ONE  12,500.00  VERIFIED_PDF_TEXT", fontsize=12)
    digital = extract_digital_pdf_page(pg)
    doc.close()

    assert digital is not None
    w0 = digital["lines"][0]["words"][0]
    assert w0["text"] == "OFFSET_WORD_ONE"
    assert 0.08 <= w0["bbox"]["x"] <= 0.18
    assert 0.04 <= w0["bbox"]["y"] <= 0.14

    # 2. Verify LocalVlmOcr preserves multi-line structure & monotonic word x when VLM merges paragraph
    vlm = LocalVlmOcr(BACKEND_DIR / "data" / "cache")
    local_lines = [
        {
            "text": "First line alpha beta",
            "bbox": {"x": 0.05, "y": 0.10, "w": 0.80, "h": 0.05},
            "words": [
                {"text": "First", "bbox": {"x": 0.05, "y": 0.10, "w": 0.12, "h": 0.05}},
                {"text": "line", "bbox": {"x": 0.20, "y": 0.10, "w": 0.10, "h": 0.05}},
                {"text": "alpha", "bbox": {"x": 0.34, "y": 0.10, "w": 0.14, "h": 0.05}},
                {"text": "beta", "bbox": {"x": 0.52, "y": 0.10, "w": 0.14, "h": 0.05}},
            ],
        },
        {
            "text": "Second line gamma delta",
            "bbox": {"x": 0.05, "y": 0.25, "w": 0.80, "h": 0.05},
            "words": [
                {"text": "Second", "bbox": {"x": 0.05, "y": 0.25, "w": 0.15, "h": 0.05}},
                {"text": "line", "bbox": {"x": 0.24, "y": 0.25, "w": 0.10, "h": 0.05}},
                {"text": "gamma", "bbox": {"x": 0.38, "y": 0.25, "w": 0.15, "h": 0.05}},
                {"text": "delta", "bbox": {"x": 0.56, "y": 0.25, "w": 0.14, "h": 0.05}},
            ],
        },
    ]
    aligned = vlm._align_lines_to_boxes(
        ["First line alphaX beta Second line gammaY delta"], local_lines
    )
    assert len(aligned) == 2
    for ln in aligned:
        xs = [w["bbox"]["x"] for w in ln["words"]]
        assert xs == sorted(xs), f"Word x jumped backward: {xs}"



