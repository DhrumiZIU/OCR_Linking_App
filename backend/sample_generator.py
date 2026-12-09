from pathlib import Path
from typing import List, Tuple

import cv2
import pymupdf as fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def generate_sample_tax_pack(out_dir: Path) -> List[Tuple[Path, str]]:
    """
    Generate realistic Indian tax documents + a blurry/skewed scanned bill
    for one-click end-to-end OCR, enhancement, and reconciliation testing.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Tuple[Path, str]] = []

    # 1. Form 26AS PDF (2 pages)
    pdf_26as = out_dir / "Form_26AS_FY2024_25.pdf"
    doc1 = fitz.open()
    p1 = doc1.new_page(width=842, height=595)
    p1.insert_text((36, 40), "FORM 26AS - ANNUAL TAX STATEMENT (AY 2025-26)", fontsize=14)
    p1.insert_text((36, 62), "Assessee PAN: ABCDE1234F   Name: HARSH CONSULTANCY SERVICES", fontsize=10)
    p1.insert_text((36, 88), "PART A - Details of Tax Deducted at Source (TDS)", fontsize=11)
    p1.insert_text(
        (36, 114),
        "Deductor Name               TAN          Sec    Ref/Inv No        Date        Gross Amt       TDS Deducted",
        fontsize=9,
    )
    rows_26as = [
        "Apex Tech Solutions Pvt Ltd  MUMB12345C  194J  INV-2025-101  12/01/2025   1,50,000.00   15,000.00",
        "Zenith Logistics Ltd         DELZ98765A  194C  INV-2025-102  25/01/2025     85,000.00    1,700.00",
        "Metro Infra Developers       BLRM44556K  194I  INV-2025-103  04/02/2025   2,40,000.00   24,000.00",
        "Surya Creative Agency        PNES77889D  194J  INV-2025-104  19/02/2025     62,500.00    6,250.00",
    ]
    y = 142
    for row in rows_26as:
        p1.insert_text((36, y), row, fontsize=9)
        y += 28

    p2 = doc1.new_page(width=842, height=595)
    p2.insert_text((36, 44), "FORM 26AS - PAGE 2 (PART B - TDS ON SALE/FEES)", fontsize=12)
    p2.insert_text(
        (36, 90),
        "Bharat Cloud Services LLP    HYDB33221M  194J  INV-2025-105  03/03/2025   1,10,000.00   11,000.00",
        fontsize=9,
    )
    doc1.save(str(pdf_26as))
    doc1.close()
    generated.append((pdf_26as, "form_26as"))

    # 2. Tally Ledger PDF (with intentional mismatch + missing entry + blurry-ready invoice match)
    pdf_ledger = out_dir / "Tally_Ledger_FY2024_25.pdf"
    doc2 = fitz.open()
    lp1 = doc2.new_page(width=842, height=595)
    lp1.insert_text((36, 40), "TALLY PRIME LEDGER EXTRACT - SUNDRY CREDITORS & TDS RECEIVABLE", fontsize=13)
    lp1.insert_text((36, 62), "Period: 01-Apr-2024 to 31-Mar-2025   PAN: ABCDE1234F", fontsize=10)
    lp1.insert_text(
        (36, 95),
        "Party Name                   Tax ID        Sec   Voucher/Inv      Date        Taxable/Gross   TDS Claimed",
        fontsize=9,
    )
    rows_ledger = [
        "Apex Tech Solutions Pvt Ltd   MUMB12345C   194J   INV-2025-101   12/01/2025   1,50,000.00   15,000.00",
        "Zenith Logistics Limited      DELZ98765A   194C   INV-2025-102   25/01/2025     85,000.00    1,700.00",
        "Metro Infra Developers        BLRM44556K   194I   INV-2025-103   04/02/2025   2,28,000.00   22,800.00",
        "Kiran Hardware Enterprises    27AABCK9123M1Z5     INV-2025-209   18/02/2025     17,700.00    2,700.00",
        "Vanguard Legal Advisors       MUMV55443E   194J   INV-2025-109   15/03/2025     95,000.00    9,500.00",
    ]
    y = 124
    for row in rows_ledger:
        lp1.insert_text((36, y), row, fontsize=9)
        y += 28
    doc2.save(str(pdf_ledger))
    doc2.close()
    generated.append((pdf_ledger, "ledger"))

    # 3. Blurry, shadowed, slightly rotated scanned bill matching Tally INV-2025-209
    bill_path = out_dir / "Blurry_Scanned_Bill_INV209.png"
    img = Image.new("RGB", (1100, 1400), (242, 238, 226))
    draw = ImageDraw.Draw(img)
    try:
        font_lg = ImageFont.truetype("/System/Library/Fonts/Supplemental/Courier New Bold.ttf", 34)
        font_md = ImageFont.truetype("/System/Library/Fonts/Supplemental/Courier New.ttf", 26)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = ImageFont.load_default()

    draw.rectangle([55, 60, 1045, 1320], outline=(85, 85, 95), width=3)
    lines_txt = [
        (90, 95, "KIRAN HARDWARE ENTERPRISES", font_lg),
        (90, 155, "GSTIN: 27AABCK9123M1Z5", font_md),
        (90, 205, "PAN: AABCK9123M", font_md),
        (90, 265, "Invoice No: INV-2025-209", font_md),
        (600, 265, "Date: 18/02/2025", font_md),
        (90, 350, "----------------------------------------------", font_md),
        (90, 410, "1. Industrial Fasteners Box     Rs. 10,000.00", font_md),
        (90, 470, "2. Heavy Duty Cables 50m        Rs.  5,000.00", font_md),
        (90, 560, "----------------------------------------------", font_md),
        (90, 630, "Taxable Value:                  Rs. 15,000.00", font_md),
        (90, 690, "CGST 9% + SGST 9% (Tax):        Rs.  2,700.00", font_md),
        (90, 770, "GRAND TOTAL:                    Rs. 17,700.00", font_lg),
    ]
    for x, yy, txt, fnt in lines_txt:
        draw.text((x, yy), txt, fill=(48, 52, 72), font=fnt)

    # Add realistic uneven lighting shadow gradient + mild blur + 2.1 deg skew
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    grad = np.linspace(1.0, 0.72, w, dtype=np.float32)[None, :]
    arr = np.clip(arr.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)
    arr = cv2.GaussianBlur(arr, (5, 5), 1.35)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -2.1, 1.0)
    arr = cv2.warpAffine(arr, mat, (w, h), borderValue=(228, 224, 212))
    cv2.imwrite(str(bill_path), arr)
    generated.append((bill_path, "invoice"))

    return generated
