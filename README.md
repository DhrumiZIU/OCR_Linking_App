# TaxLens OCR
**Offline Hybrid OCR · Tax Compliance · Click-to-Source Document Reconciliation · Desktop App**

---

## Tech Stack

| Layer | Technology |
|---|---|
| Desktop shell | Electron 35 |
| Frontend UI | React 19 + Vite 6 |
| Icons | Lucide React |
| Backend API | Python 3 · FastAPI · Uvicorn |
| Database | SQLite (local, single-device) |
| Image processing | OpenCV · Pillow · NumPy |
| Digital PDF extraction | PyMuPDF (fitz) |
| Scan / handwriting OCR | Apple VisionKit (Swift binary `vision_ocr`) |
| Local AI OCR | mlx-vlm (Apple Silicon, no API key) |
| Cloud AI OCR | Gemini / GPT-4o (optional, requires API key) |

---

## Features

### Document Ingestion
- Upload PDF, PNG, JPG, TIFF, BMP, WebP, ZIP archives
- Drag & drop or Browse Local Files
- Auto document-type detection (Invoice, Form 26AS, Ledger, etc.)
- Security validation: magic bytes, ZIP bomb detection, PDF JavaScript scan, blocked extensions

### OCR & Extraction
- 4-tier hybrid OCR pipeline — auto-selects best tier per page
- Multi-variant passes: 2 image enhancement variants × 2 language-correction settings = 4 passes per page
- Word-level merge of all passes — picks best lines, inserts missing lines
- Confidence scoring & blur detection per page

### Tax Intelligence
- Structured entity extraction: GSTIN, PAN, TAN, amounts, dates, party names, ref numbers
- Match & Reconcile across two documents with fuzzy matching
- Mismatch detection with amount-diff highlighting
- 1000-Page full-text search

### Navigation & Export
- Bidirectional click-to-source: entity row ↔ source document word
- Source viewer scrollable across all pages (no prev/next buttons)
- Clear White Doc view with clean text overlay
- Export: JSON (with full metadata), TXT, White PDF, Reconciliation CSV

---

## 4-Tier OCR Pipeline

```
Upload
  │
  ▼
Security Validation (magic bytes, ZIP bomb, PDF JS scan)
  │
  ▼
Tier 1 — PyMuPDF          → Digital text extraction (confidence ~99%)
  │  if low confidence
  ▼
Image Enhancement          → Upscale 2600px · CLAHE · ink isolation
  │                           deskew · unsharp mask · ruled-line removal
  ▼
Tier 2 — Apple Vision OCR → 2 variants × 2 language correction = 4 passes
  │  if still low / blurry
  ▼
Tier 3 — mlx-vlm          → Local LLM for hard handwriting (no API key)
  │  if API key set
  ▼
Tier 4 — Gemini / GPT-4o  → Cloud AI fallback

  ▼
Word-Level Result Merge    → Best lines from all passes · dedup · re-sort
  │
  ▼
Tax Entity Extraction      → GSTIN · PAN · TAN · Amounts · Dates
  │
  ▼
SQLite Database            → pages · entities · bboxes · confidence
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
8. Binarized blend
9. Edge padding (prevents corner clipping after deskew)
10. Deskew with canvas expansion (no content clipping)

---

## Project Structure

```
OCR2/
├── backend/
│   ├── main.py              FastAPI routes, security validation, export
│   ├── ocr_engine.py        4-tier hybrid OCR, multi-variant passes, word merge
│   ├── image_enhance.py     CV preprocessing pipeline
│   ├── tax_parser.py        Entity extraction & document classification
│   ├── matcher.py           Fuzzy reconciliation logic
│   ├── db.py                SQLite schema & queries
│   ├── local_vlm.py         mlx-vlm integration
│   ├── sample_generator.py  Sample tax pack generator
│   └── vision_ocr.swift     Apple VisionKit subprocess (compiled → bin/vision_ocr)
├── desktop/
│   ├── electron/main.cjs    Electron process, backend subprocess, port management
│   ├── src/
│   │   ├── App.jsx           Root state, tab routing, bidirectional navigation
│   │   ├── api.js            All fetch calls to FastAPI
│   │   ├── styles.css        Full design system, dark theme
│   │   └── components/
│   │       ├── SourceViewer.jsx     Right panel — scrollable all-page source view
│   │       ├── CleanSheetView.jsx   Clear White Doc + JSON/TXT export
│   │       ├── EntitiesView.jsx     Extracted Data table
│   │       ├── ReconcileView.jsx    Match & Reconcile
│   │       └── SearchView.jsx       1000-Page Search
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

## Advantages

- 100% offline — no data leaves your machine (Tiers 1–3)
- Works on handwritten, blurry, scanned, and digital PDFs
- Multi-pass OCR with auto-merge for maximum accuracy
- Bidirectional click-to-source navigation
- Security-validated uploads — no malware execution risk
- Structured tax entity extraction out of the box
- No subscription — runs entirely on local Apple Silicon hardware
- Fuzzy reconciliation across multiple documents

## Disadvantages

- macOS only — Apple Vision & mlx-vlm are Apple Silicon exclusive
- mlx-vlm local model needs RAM & first-load time
- Cloud AI (Tier 4) requires an API key + internet connection
- Complex handwriting still benefits from human review
- No multi-user / cloud sync — single-device SQLite only
- System `npm` broken — must use `node_modules/.bin/` directly
