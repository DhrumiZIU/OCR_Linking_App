# OCR
**Cross-Platform Offline Hybrid OCR · Tax Compliance · Click-to-Source Document Reconciliation · Desktop App**

---

## Tech Stack

| Layer | Technology |
|---|---|
| Desktop shell | Electron 35 |
| Frontend UI | React 19 + Vite 6 |
| Icons | Lucide React |
| Backend API | Python 3 · FastAPI · Uvicorn |
| Database | SQLite (local, single-device) |
| Image processing | OpenCV · NumPy |
| Digital PDF extraction | PyMuPDF (fitz) |
| OCR — macOS (best) | Apple VisionKit (Swift binary `vision_ocr`, ~99% accuracy) |
| OCR — cross-platform A | PaddleOCR (Windows/Linux/Mac, Python ≤3.12, ~97% accuracy) |
| OCR — cross-platform B | EasyOCR (all OS, Python 3.15+, ~82% accuracy) |
| Local AI OCR | mlx-vlm (Apple Silicon only, no API key) |
| Cloud AI OCR | Gemini / GPT-4o (optional, requires API key) |

---

## Features

### Document Ingestion
- Upload PDF, PNG, JPG, TIFF, BMP, WebP, HEIC, ZIP archives
- Drag & drop or Browse Local Files
- Auto document-type detection (Invoice, Form 26AS, AIS, GSTR-2B, Ledger, Bank Statement, ITR)
- Security validation: magic bytes, ZIP bomb detection, PDF JavaScript scan, blocked extensions
- ZIP batch ingestion — extracts and processes all supported files inside

### OCR & Extraction
- 4-tier hybrid OCR pipeline — auto-selects best tier per page
- **Cross-platform OCR engine auto-selection**: Swift Vision (Mac) → PaddleOCR → EasyOCR
- Multi-variant passes: 2 image enhancement variants × 2 language-correction settings = up to 4 passes per page
- Word-level merge of all passes — upgrades lines, inserts missed lines
- **Auto page orientation correction** — detects and fixes 90°/180°/270° rotation before OCR
- Manual page rotation endpoint (`POST /rotate`) with fresh OCR re-scan
- Confidence scoring, blur detection, skew measurement per page
- Per-page re-OCR with selectable engine (auto / vision_enhanced / local_vlm / cloud_ai)

### Tax Intelligence
- Structured entity extraction: GSTIN, PAN, TAN, amounts, dates, party names, ref numbers, TDS sections
- OCR confusion correction for PAN/GSTIN (O↔0, I↔1, etc.)
- Document classification via keyword hints (Form 26AS, AIS, GSTR-2B, ITR, Ledger, Bank Statement, Invoice)
- Match & Reconcile across two documents with fuzzy matching
- Mismatch detection with amount-diff highlighting
- 1000-Page full-text search with per-page results

### Navigation & Export
- Bidirectional click-to-source: entity row ↔ source document word
- Reverse navigation: click OCR word/line in Source Viewer → highlight matching entity row or sheet line
- Drag-to-pan and horizontal scroll when zoomed in Source Viewer
- Clear White Doc view — clean text overlay, editable, filterable
- Export: JSON (with full metadata + per-line bboxes), TXT, White PDF, Reconciliation CSV
- Demo sample pack (Form 26AS, Tally Ledger, blurry handwritten bill)

---

## OCR Engine Auto-Selection

`create_ocr_client()` picks the best available engine at startup:

| Priority | Engine | Platform | Accuracy | Requirement |
|---|---|---|---|---|
| 1 | Apple VisionKit (Swift binary) | macOS only | ~99% | `bin/vision_ocr` present |
| 2 | PaddleOCR | Windows / Linux / Mac | ~97% | Python ≤3.12 + `paddlepaddle` |
| 3 | EasyOCR | All OS (incl. Python 3.15) | ~82% | `easyocr` package |

All three share the same `recognize()` interface so the rest of the pipeline is engine-agnostic.

---

## 4-Tier OCR Pipeline

```
Upload
  │
  ▼
Security Validation (magic bytes, ZIP bomb, PDF JS scan, blocked extensions)
  │
  ▼
Tier 1 — PyMuPDF           → Digital text extraction (~99% confidence)
  │  if low text quality
  ▼
Auto Orientation Detection  → Score 0°/90°/180°/270°; apply best rotation
  │
  ▼
Image Enhancement           → Upscale 2600px · CLAHE · ink isolation
  │                            deskew · unsharp mask · ruled-line removal
  │                            Variant 1: blur/contrast enhance
  │                            Variant 2: binarized handwriting pipeline
  ▼
Tier 2 — Local Vision OCR   → Swift Vision (Mac) OR PaddleOCR OR EasyOCR
  │  2 variants × 2 lang-correction = up to 4 passes
  │  if still low / blurry / handwritten
  ▼
Tier 3A — mlx-vlm           → Local VLM (Apple Silicon, Qwen3-VL-2B, no API key)
  │  if API key set
  ▼
Tier 3B — Gemini / GPT-4o   → Cloud AI fallback (optional)
  │
  ▼
Word-Level Result Merge     → Best structural anchor · upgrade lines · insert missed lines
  │
  ▼
Tax Entity Extraction       → GSTIN · PAN · TAN · Amounts · Dates · Party Names
  │
  ▼
SQLite Database             → pages · entities · bboxes · confidence · cache paths
```

---

## Image Enhancement Pipeline

1. Load image upright (EXIF-aware)
2. Upscale to 2600px long edge
3. Blue ink isolation (perceptual luminance − blue tint)
4. Ruled-line removal (morphological open, wide horizontal kernel)
5. LAB colorspace shadow normalisation
6. CLAHE contrast enhancement (clip 3.5)
7. Unsharp masking (2.8× strength)
8. Binarized blend (Variant 2: full binarization for handwriting)
9. Edge padding (prevents corner clipping after deskew)
10. Deskew with canvas expansion (no content clipping)

---

## Project Structure

```
OCR2/
├── backend/
│   ├── main.py              FastAPI routes, security validation, export, rotate endpoint
│   ├── ocr_engine.py        4-tier OCR, cross-platform engine auto-select, word merge
│   ├── image_enhance.py     CV preprocessing pipeline
│   ├── tax_parser.py        Entity extraction & document classification
│   ├── matcher.py           Fuzzy reconciliation logic
│   ├── db.py                SQLite schema & queries
│   ├── local_vlm.py         mlx-vlm integration (Apple Silicon)
│   ├── sample_generator.py  Sample tax pack generator
│   └── bin/vision_ocr       Apple VisionKit compiled Swift subprocess (macOS only)
├── desktop/
│   ├── electron/main.cjs    Electron process, backend subprocess, port management
│   ├── src/
│   │   ├── App.jsx           Root state, tab routing, bidirectional navigation
│   │   ├── api.js            All fetch calls to FastAPI
│   │   ├── styles.css        Full design system, dark theme
│   │   └── components/
│   │       ├── SourceViewer.jsx     Right panel — drag-to-pan, zoom, all-page scroll
│   │       ├── CleanSheetView.jsx   Clear White Doc + JSON/TXT/PDF export
│   │       ├── EntityTable.jsx      Extracted Data table
│   │       ├── ReconcileView.jsx    Match & Reconcile
│   │       ├── SearchView.jsx       1000-Page Search
│   │       └── SettingsModal.jsx    Engine settings (VLM, Cloud AI, thresholds)
└── data/
    ├── uploads/             Uploaded files
    ├── cache/               Enhanced images, OCR cache
    └── taxlens.db           SQLite database
```

---

## How to Run

```bash
cd desktop
node_modules/.bin/vite build          # build frontend
node_modules/.bin/electron .          # launch app
```

> **Note:** System `npm` is broken on this machine. Always use `node_modules/.bin/` directly.

---

## Supported Document Types

| Type | Key | Auto-detected by |
|---|---|---|
| Form 26AS | `form_26as` | "26as", "deductor", "bsr code" |
| AIS Statement | `ais` | "annual information statement", "sft-" |
| GSTR-2B | `gstr_2b` | "igst", "cgst", "sgst", "gstin of supplier" |
| ITR / Tax Return | `itr` | "income tax return", "assessment year" |
| Tally Ledger | `ledger` | "debit", "credit", "dr", "cr", "tally" |
| Bank Statement | `bank_statement` | "ifsc", "withdrawal", "closing balance" |
| Bill / Invoice | `invoice` | "tax invoice", "taxable value", "grand total" |
| Other | `other` | fallback |

---

## Advantages

- **Cross-platform** — works on macOS, Windows, Linux (PaddleOCR / EasyOCR fallback)
- 100% offline — no data leaves your machine (Tiers 1–3)
- Works on handwritten, blurry, scanned, and digital PDFs
- Auto-detects and corrects sideways/upside-down pages before OCR
- Multi-pass OCR with auto-merge for maximum accuracy
- Bidirectional click-to-source + reverse (word → entity) navigation
- Security-validated uploads — no malware execution risk
- Structured tax entity extraction with OCR confusion correction
- No subscription — runs entirely on local hardware
- Fuzzy reconciliation across multiple documents with CSV export

## Disadvantages

- mlx-vlm local VLM (Tier 3A) is Apple Silicon only
- Cloud AI (Tier 3B) requires an API key + internet connection
- EasyOCR fallback (~82% accuracy) less precise than Swift Vision on printed text
- Complex handwriting still benefits from human review
- No multi-user / cloud sync — single-device SQLite only
- System `npm` broken — must use `node_modules/.bin/` directly
