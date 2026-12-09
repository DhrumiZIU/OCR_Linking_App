# TaxLens OCR — Offline Desktop Document Intelligence & Tax Reconciliation

Offline macOS desktop application for processing blurry scans, messy handwriting, images, and PDFs up to **1,000+ pages**, extracting structured tax & accounting entities, reconciling documents (e.g. Form 26AS / GSTR-2B / ITR vs Tally Ledger / Handwritten Bills), and **click-to-source provenance highlighting**.

## Architecture

1. **Tier 1 — Native Digital PDF Streaming (`PyMuPDF`)**: Extracts selectable text and exact word/line bounding boxes at high speed (~500+ pages/sec) with minimal RAM footprint on 8 GB Apple Silicon machines.
2. **Tier 2 — Adaptive Blur/Handwriting Enhancement + Local Apple Vision OCR (`OpenCV` + `Swift VNRecognizeTextRequest`)**: Measures Laplacian blur, contrast, and skew; automatically upscales, removes uneven paper shadows, deskews, applies CLAHE + adaptive unsharp deblurring, and runs 100% offline Neural Engine OCR with word-level bounding boxes.
3. **Tier 3 — Optional Hybrid Cloud Vision AI Fallback**: Disabled by default for 100% local privacy. When enabled in **Engine Settings**, only low-confidence or severely blurry/handwritten pages fall back to Gemini or OpenAI-compatible Vision APIs.
4. **Tax Parser & Cross-Document Reconciliation (`SQLite FTS5` + `RapidFuzz`)**: Extracts PAN, TAN, GSTIN, TDS sections, Invoice/Challan refs, Dates, Taxable/Tax/Total amounts with per-field bounding boxes, indexes all pages for instant full-text search, and highlights exact mismatches and missing entries.

## Quick Start

```bash
cd /Users/harshmarodia/.gemini/antigravity/scratch/taxlens-ocr/desktop
npm start
```

Or double-click `launch_desktop.command` in Finder.

## Running Backend Tests

```bash
cd /Users/harshmarodia/.gemini/antigravity/scratch/taxlens-ocr
.venv/bin/pytest -v backend/tests/test_pipeline.py
```
