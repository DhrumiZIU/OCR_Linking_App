import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# Tax & Accounting Regex Patterns (Indian & General)
PAN_RE = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")
TAN_RE = re.compile(r"\b([A-Z]{4}[0-9]{5}[A-Z])\b")
GSTIN_RE = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b")
TDS_SEC_RE = re.compile(
    r"\b(?:u/s|sec(?:tion)?\.?\s*)?(192[A-B]?|194(?:IA|IB|IC|DA|EE|LA|LB|LC|LD|[A-Z])?|195|206C(?:1H)?)\b",
    re.IGNORECASE,
)
REF_RE = re.compile(
    r"(?:\b(?:INVOICE\s*(?:NO\.?|NUM|NUMBER|#)|INV\.?\s*(?:NO\.?|#)|BILL\s*(?:NO\.?|#)|CHALLAN\s*(?:NO\.?|#)|VOUCHER\s*(?:NO\.?|#)|VCH\s*(?:NO\.?|#)|REF(?:ERENCE)?\s*(?:NO\.?|#)|UTR\s*(?:NO\.?|#)?|CIN\s*(?:NO\.?|#)?|DOC\s*(?:NO\.?|#))\b[:\s#-]*([A-Z0-9][A-Z0-9/-]{2,24})\b)"
    r"|(?:\b((?:INV|BILL|VCH|CHLN|REC)[-/][A-Z0-9/-]{3,22})\b)",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}[-\s](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-\s,]?\d{2,4}|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
AMOUNT_TOKEN_RE = re.compile(
    r"(?:(?:₹|Rs\.?|INR)\s*)?(\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d+\.\d{2}|\b\d{4,10}\b)"
)
# Plain large integer amounts (e.g., "50000" on a ledger line) — lower priority than formatted
PLAIN_INT_AMOUNT_RE = re.compile(r"(?<!\d)(\d{4,10})(?!\d)")
CURRENCY_PREFIX_NUM_RE = re.compile(
    r"(?:₹|Rs\.?|INR)\s*([0-9,]+(?:\.\d{1,2})?)", re.IGNORECASE
)

DOC_TYPE_HINTS = {
    "form_26as": ["26as", "annual tax statement", "deductor", "bsr code", "tax deducted"],
    "ais": ["annual information statement", "ais", "sft-", "reported value"],
    "gstr_2b": ["gstr-2b", "gstr2b", "itc available", "igst", "cgst", "sgst", "gstin of supplier"],
    "itr": ["income tax return", "itr-", "assessment year", "gross total income", "total tax payable", "schedule tds"],
    "ledger": ["ledger", "trial balance", "journal", "voucher", "debit", "credit", "dr", "cr", "tally"],
    "bank_statement": ["bank statement", "account statement", "ifsc", "withdrawal", "deposit", "closing balance"],
    "invoice": ["tax invoice", "invoice no", "bill of supply", "taxable value", "grand total", "total amount", "receipt"],
}


def classify_document(text: str, filename: str = "") -> str:
    combined = f"{filename}\n{text[:6000]}".lower()
    best_type = "other"
    best_hits = 0
    for doc_type, hints in DOC_TYPE_HINTS.items():
        hits = 0
        for h in hints:
            if len(h) <= 5 and h.isalnum():
                if re.search(rf"\b{re.escape(h)}\b", combined):
                    hits += 1
            elif h in combined:
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_type = doc_type
    return best_type if best_hits > 0 else "other"


def normalize_date(raw_date: str) -> str:
    s = raw_date.strip().replace(",", "")
    formats = [
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%d.%m.%y",
        "%Y-%m-%d",
        "%d-%b-%Y",
        "%d %b %Y",
        "%d-%B-%Y",
        "%d %B %Y",
        "%d-%b-%y",
        "%d %b %y",
        "%m/%d/%Y",
        "%m-%d-%Y",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw_date.strip()


def _parse_amount(num_str: str) -> Optional[float]:
    cleaned = num_str.replace(",", "").strip()
    try:
        val = float(cleaned)
        if 0.0 <= val <= 1e11:
            return round(val, 2)
    except ValueError:
        pass
    return None


def _ocr_fix_alnum_code(text: str, pattern_type: str) -> str:
    """Clean common OCR confusions inside explicit PAN/GSTIN context."""
    # Strip common OCR noise characters before processing
    t = re.sub(r"[^A-Z0-9]", "", text.upper().replace(" ", "").replace("-", ""))
    to_digit = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "1"}
    to_alpha = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A"}
    if pattern_type == "pan" and len(t) == 10:
        chars = list(t)
        for i in (0, 1, 2, 3, 4, 9):
            chars[i] = to_alpha.get(chars[i], chars[i])
        for i in (5, 6, 7, 8):
            chars[i] = to_digit.get(chars[i], chars[i])
        return "".join(chars)
    if pattern_type == "gstin" and len(t) == 15:
        chars = list(t)
        for i in (0, 1, 7, 8, 9, 10):
            chars[i] = to_digit.get(chars[i], chars[i])
        for i in (2, 3, 4, 5, 6, 11):
            chars[i] = to_alpha.get(chars[i], chars[i])
        # Position 13 (14th char) in Indian GSTIN is always 'Z'
        if chars[13] in ("2", "7"):
            chars[13] = "Z"
        return "".join(chars)
    return t


def _union_bbox(boxes: List[Dict[str, float]]) -> Dict[str, float]:
    valid = [b for b in boxes if b and "x" in b and "y" in b]
    if not valid:
        return {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
    min_x = min(b["x"] for b in valid)
    min_y = min(b["y"] for b in valid)
    max_x = max(b["x"] + b["w"] for b in valid)
    max_y = max(b["y"] + b["h"] for b in valid)
    return {
        "x": round(min_x, 5),
        "y": round(min_y, 5),
        "w": round(max(0.004, max_x - min_x), 5),
        "h": round(max(0.004, max_y - min_y), 5),
    }


def _find_token_bbox(
    needle: Any, lines: List[Dict[str, Any]], fallback_bbox: Dict[str, float]
) -> Dict[str, float]:
    """Locate the tightest bounding box among OCR words matching needle."""
    if needle is None or needle == "":
        return fallback_bbox
    needle_str = str(needle)
    norm_needle = re.sub(r"[^a-z0-9]", "", needle_str.lower())
    if not norm_needle:
        return fallback_bbox

    # 1. Exact/substring word match
    for ln in lines:
        words = ln.get("words") or []
        for wb in words:
            w_norm = re.sub(r"[^a-z0-9]", "", str(wb.get("text", "")).lower())
            if not w_norm:
                continue
            if w_norm == norm_needle or (len(norm_needle) >= 3 and norm_needle in w_norm):
                return wb["bbox"]

        # Consecutive words on the SAME line (e.g. split currency/digits or party name)
        same_line_hits: List[Dict[str, float]] = []
        for wb in words:
            w_norm = re.sub(r"[^a-z0-9]", "", str(wb.get("text", "")).lower())
            if len(w_norm) >= 3 and w_norm in norm_needle:
                same_line_hits.append(wb["bbox"])
        if len(same_line_hits) >= 2:
            return _union_bbox(same_line_hits)

    # 2. Multi-word phrase match inside a line
    tokens = [re.sub(r"[^a-z0-9]", "", t.lower()) for t in needle_str.split() if len(t) >= 2]
    if tokens:
        for ln in lines:
            ln_norm = re.sub(r"[^a-z0-9]", "", str(ln.get("text", "")).lower())
            if all(tok in ln_norm for tok in tokens[:3]):
                word_hits = [
                    wb["bbox"]
                    for wb in (ln.get("words") or [])
                    if any(tok in re.sub(r"[^a-z0-9]", "", str(wb.get("text", "")).lower()) for tok in tokens)
                ]
                if word_hits:
                    return _union_bbox(word_hits)
                return ln.get("bbox") or fallback_bbox

    return fallback_bbox


def _extract_amounts_from_line(text: str) -> List[Tuple[str, float]]:
    found: List[Tuple[str, float]] = []
    seen_spans: List[Tuple[int, int]] = []

    for m in CURRENCY_PREFIX_NUM_RE.finditer(text):
        val = _parse_amount(m.group(1))
        if val is not None and val > 0:
            found.append((m.group(1), val))
            seen_spans.append(m.span())

    for m in AMOUNT_TOKEN_RE.finditer(text):
        s, e = m.span()
        if any(not (e <= ss or s >= se) for ss, se in seen_spans):
            continue
        raw = m.group(1)
        # Skip 4-10 digit plain integers that look like years or ID numbers unless large
        if raw.isdigit() and len(raw) <= 6:
            as_int = int(raw)
            # Likely a year or small code — skip unless it looks like a round money value
            if 1900 <= as_int <= 2100:
                continue
        val = _parse_amount(raw)
        if val is not None and val > 0:
            found.append((raw, val))
            seen_spans.append((s, e))

    # De-duplicate keeping first occurrence of same value
    deduped: List[Tuple[str, float]] = []
    seen_vals: set = set()
    for raw, val in found:
        key = round(val, 2)
        if key not in seen_vals:
            deduped.append((raw, val))
            seen_vals.add(key)
    return deduped


def _group_lines_into_rows(lines: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group OCR line observations that share the same horizontal visual row."""
    if not lines:
        return []
    sorted_lines = sorted(lines, key=lambda l: (l["bbox"]["y"], l["bbox"]["x"]))
    rows: List[List[Dict[str, Any]]] = []
    for ln in sorted_lines:
        cy = ln["bbox"]["y"] + ln["bbox"]["h"] * 0.5
        placed = False
        for row in reversed(rows[-4:]):
            rcy = sum(r["bbox"]["y"] + r["bbox"]["h"] * 0.5 for r in row) / len(row)
            tol = max(0.014, row[0]["bbox"]["h"] * 0.85)
            if abs(cy - rcy) <= tol:
                row.append(ln)
                placed = True
                break
        if not placed:
            rows.append([ln])
    for row in rows:
        row.sort(key=lambda l: l["bbox"]["x"])
    return rows


def _extract_party_name_from_text(text: str) -> str:
    # Remove known structured IDs, dates, amounts, and common labels
    cleaned = text
    for rx in (GSTIN_RE, PAN_RE, TAN_RE, DATE_RE, CURRENCY_PREFIX_NUM_RE, AMOUNT_TOKEN_RE):
        cleaned = rx.sub(" ", cleaned)
    cleaned = re.sub(
        r"\b(inv(?:oice)?|bill|no\.?|date|dt|gstin|pan|tan|tds|u/s|sec|section|total|taxable|cgst|sgst|igst|tax|amount|amt|dr|cr|rs|inr|paid|by|to|from|vendor|party|name|particulars|sl\.?|sr\.?)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[:#|/\\_\-]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,;-")
    # Keep alphabetic candidate name
    words = [w for w in cleaned.split() if any(c.isalpha() for c in w) and len(w) >= 2]
    candidate = " ".join(words[:6])
    return candidate if len(candidate) >= 3 else ""


def _parse_single_line_or_row(
    row_lines: List[Dict[str, Any]],
    doc_id: str,
    page_number: int,
    entry_index: int,
    doc_type: str,
    mode: str,
) -> Optional[Dict[str, Any]]:
    row_text = "  ".join(ln["text"] for ln in row_lines).strip()
    if len(row_text) < 4:
        return None

    # Ignore obvious table header lines (must have 3+ header words AND no amounts)
    lower = row_text.lower()
    header_markers = ("particulars", "deductor name", "date of", "invoice no", "taxable value", "sl no", "s.no")
    if sum(1 for h in header_markers if h in lower) >= 2 and not AMOUNT_TOKEN_RE.search(row_text):
        return None

    amounts = _extract_amounts_from_line(row_text)
    gstin_m = GSTIN_RE.search(row_text)
    pan_m = PAN_RE.search(row_text)
    tan_m = TAN_RE.search(row_text)
    date_m = DATE_RE.search(row_text)
    tds_m = TDS_SEC_RE.search(row_text)
    ref_m = REF_RE.search(row_text)

    # Also catch explicit PAN: XXXXX1234X with OCR confusion
    pan_val = pan_m.group(1) if pan_m else ""
    if not pan_val:
        ctx_pan = re.search(r"\bPAN[:\s#-]+([A-Z0-9]{10})\b", row_text, re.IGNORECASE)
        if ctx_pan:
            fixed = _ocr_fix_alnum_code(ctx_pan.group(1), "pan")
            if PAN_RE.match(fixed):
                pan_val = fixed

    gstin_val = gstin_m.group(1) if gstin_m else ""
    gstin_raw = gstin_val
    if not gstin_val:
        ctx_gstin = re.search(r"\bGST(?:IN)?[:\s#-]+([A-Z0-9]{15})\b", row_text, re.IGNORECASE)
        if ctx_gstin:
            raw_g = ctx_gstin.group(1)
            fixed_g = _ocr_fix_alnum_code(raw_g, "gstin")
            if GSTIN_RE.match(fixed_g):
                gstin_val = fixed_g
                gstin_raw = raw_g

    if not pan_val and gstin_val and len(gstin_val) == 15:
        pan_val = gstin_val[2:12]

    tan_val = tan_m.group(1) if tan_m else ""
    date_raw = date_m.group(1) if date_m else ""
    date_norm = normalize_date(date_raw) if date_raw else ""
    tds_val = tds_m.group(1).upper() if tds_m else ""
    ref_val = ""
    if ref_m:
        ref_val = (ref_m.group(1) or ref_m.group(2) or "").strip()

    # Require at least one monetary amount + another financial signal (or 2+ amounts on a row)
    has_anchor = bool(gstin_val or pan_val or tan_val or ref_val or date_norm or tds_val)
    if not amounts or (not has_anchor and len(amounts) < 2):
        return None

    # Assign amounts heuristically:
    # Usually on tabular rows: [Taxable, Tax/TDS, Total] or [Amount, Tax] or [Debit, Credit]
    total_amt: Optional[float] = None
    tax_amt: Optional[float] = None
    taxable_amt: Optional[float] = None

    total_raw = amounts[-1][0]
    tax_raw = ""
    taxable_raw = ""

    if len(amounts) == 1:
        total_amt = amounts[0][1]
    elif len(amounts) == 2:
        a1_raw, a1 = amounts[0]
        a2_raw, a2 = amounts[1]
        if a2 < a1 * 0.45:
            # Likely [Gross/Taxable, TDS/GST]
            taxable_amt, taxable_raw = a1, a1_raw
            tax_amt, tax_raw = a2, a2_raw
            total_amt, total_raw = a1, a1_raw
        else:
            taxable_amt, taxable_raw = a1, a1_raw
            total_amt, total_raw = a2, a2_raw
    else:
        # 3+ numbers on row: examine max vs sum
        vals = [a[1] for a in amounts]
        taxable_raw, taxable_amt = amounts[0]
        total_raw, total_amt = amounts[-1]
        # Middle value(s) often CGST/SGST/IGST/TDS
        mid_sum = round(sum(vals[1:-1]), 2)
        if abs((taxable_amt + mid_sum) - total_amt) <= max(2.0, total_amt * 0.02):
            tax_amt = mid_sum
            tax_raw = amounts[1][0]
        elif vals[1] < taxable_amt:
            tax_raw, tax_amt = amounts[1]

    party_name = _extract_party_name_from_text(row_text)
    row_bbox = _union_bbox([ln["bbox"] for ln in row_lines])
    mean_conf = sum(float(ln.get("confidence") or 1.0) for ln in row_lines) / len(row_lines)

    field_bboxes: Dict[str, Dict[str, float]] = {}
    if total_raw:
        field_bboxes["total_amount"] = _find_token_bbox(total_raw, row_lines, row_bbox)
    if tax_raw:
        field_bboxes["tax_amount"] = _find_token_bbox(tax_raw, row_lines, row_bbox)
    if taxable_raw:
        field_bboxes["taxable_amount"] = _find_token_bbox(taxable_raw, row_lines, row_bbox)
    if gstin_val:
        field_bboxes["gstin"] = _find_token_bbox(gstin_raw or gstin_val, row_lines, row_bbox)
    if pan_val:
        field_bboxes["pan"] = _find_token_bbox(pan_val, row_lines, row_bbox)
    if tan_val:
        field_bboxes["tan"] = _find_token_bbox(tan_val, row_lines, row_bbox)
    if ref_val:
        field_bboxes["ref_number"] = _find_token_bbox(ref_val, row_lines, row_bbox)
    if date_raw:
        field_bboxes["doc_date"] = _find_token_bbox(date_raw, row_lines, row_bbox)
    if party_name:
        field_bboxes["party_name"] = _find_token_bbox(party_name, row_lines, row_bbox)

    category = "general_field"
    if doc_type in ("form_26as", "ais") or tds_val or tan_val:
        category = "tds_deduction"
    elif doc_type == "gstr_2b" or (gstin_val and ref_val):
        category = "gst_invoice"
    elif doc_type == "ledger":
        category = "ledger_entry"
    elif doc_type == "bank_statement":
        category = "bank_txn"
    elif doc_type == "itr":
        category = "income_summary"
    elif doc_type == "invoice":
        category = "gst_invoice"

    return {
        "id": str(uuid.uuid4()),
        "doc_id": doc_id,
        "page_number": page_number,
        "entry_index": entry_index,
        "category": category,
        "party_name": party_name,
        "pan": pan_val,
        "tan": tan_val,
        "gstin": gstin_val,
        "ref_number": ref_val,
        "doc_date": date_norm,
        "tds_section": tds_val,
        "taxable_amount": taxable_amt,
        "tax_amount": tax_amt,
        "total_amount": total_amt,
        "raw_snippet": row_text[:500],
        "confidence": round(mean_conf, 3),
        "engine_used": mode,
        "bbox": row_bbox,
        "field_bboxes": field_bboxes,
    }


def _synthesize_single_document_card(
    lines: List[Dict[str, Any]],
    doc_id: str,
    page_number: int,
    doc_type: str,
    mode: str,
) -> Optional[Dict[str, Any]]:
    """
    For handwritten receipts, single-page invoices, or tax challans where fields are
    spread vertically across the page (header vendor, middle GSTIN/Inv, bottom totals),
    synthesize a consolidated entry whose field_bboxes point to each exact spot on the page.
    """
    if not lines:
        return None

    rows = _group_lines_into_rows(lines)
    row_texts = ["  ".join(ln["text"] for ln in r) for r in rows]
    full_text = "\n".join(row_texts)
    gstin_m = GSTIN_RE.search(full_text)
    pan_m = PAN_RE.search(full_text)
    tan_m = TAN_RE.search(full_text)
    date_m = DATE_RE.search(full_text)
    tds_m = TDS_SEC_RE.search(full_text)
    ref_m = REF_RE.search(full_text)

    gstin_val = gstin_m.group(1) if gstin_m else ""
    gstin_raw = gstin_val
    if not gstin_val:
        ctx_gstin = re.search(r"\bGST(?:IN)?[:\s#-]+([A-Z0-9]{15})\b", full_text, re.IGNORECASE)
        if ctx_gstin:
            raw_g = ctx_gstin.group(1)
            fixed_g = _ocr_fix_alnum_code(raw_g, "gstin")
            if GSTIN_RE.match(fixed_g):
                gstin_val = fixed_g
                gstin_raw = raw_g

    pan_val = pan_m.group(1) if pan_m else (gstin_val[2:12] if len(gstin_val) == 15 else "")
    tan_val = tan_m.group(1) if tan_m else ""
    date_raw = date_m.group(1) if date_m else ""
    date_norm = normalize_date(date_raw) if date_raw else ""
    tds_val = tds_m.group(1).upper() if tds_m else ""
    ref_val = (ref_m.group(1) or ref_m.group(2) or "").strip() if ref_m else ""

    total_amt = None
    total_raw = ""
    taxable_amt = None
    taxable_raw = ""
    tax_amt = None
    tax_raw = ""

    # Scan visual rows (label + right-aligned amount merged) for totals/taxes
    all_amounts: List[Tuple[str, float, str]] = []
    for txt in row_texts:
        low = txt.lower()
        amts = _extract_amounts_from_line(txt)
        for raw, val in amts:
            all_amounts.append((raw, val, txt))
            if any(k in low for k in ("grand total", "net payable", "total amount", "invoice total", "total payable", "amount payable")):
                total_raw, total_amt = raw, val
            elif any(k in low for k in ("taxable", "sub total", "subtotal", "basic")):
                taxable_raw, taxable_amt = raw, val
            elif any(k in low for k in ("cgst", "sgst", "igst", "tds", "total tax", "gst", "tax")):
                tax_amt = round((tax_amt or 0.0) + val, 2)
                if not tax_raw:
                    tax_raw = raw
            elif "total" in low:
                total_raw, total_amt = raw, val

    if total_amt is None and all_amounts:
        # Largest amount on a single invoice/challan is usually grand total
        best = max(all_amounts, key=lambda x: x[1])
        total_raw, total_amt = best[0], best[1]

    if total_amt is None and not (gstin_val or pan_val or ref_val):
        return None

    # Party name usually in top 6 visual rows
    party_name = ""
    for txt in row_texts[:6]:
        low = txt.lower()
        if any(skip in low for skip in ("tax invoice", "receipt", "bill", "challan", "original", "date", "gstin", "phone", "mob")):
            continue
        cand = _extract_party_name_from_text(txt)
        if len(cand) >= 4:
            party_name = cand
            break

    field_bboxes: Dict[str, Dict[str, float]] = {}
    page_fallback = _union_bbox([ln["bbox"] for ln in lines])
    if total_raw:
        field_bboxes["total_amount"] = _find_token_bbox(total_raw, lines, page_fallback)
    if tax_raw:
        field_bboxes["tax_amount"] = _find_token_bbox(tax_raw, lines, page_fallback)
    if taxable_raw:
        field_bboxes["taxable_amount"] = _find_token_bbox(taxable_raw, lines, page_fallback)
    if gstin_val:
        field_bboxes["gstin"] = _find_token_bbox(gstin_raw or gstin_val, lines, page_fallback)
    if pan_val:
        field_bboxes["pan"] = _find_token_bbox(pan_val, lines, page_fallback)
    if tan_val:
        field_bboxes["tan"] = _find_token_bbox(tan_val, lines, page_fallback)
    if ref_val:
        field_bboxes["ref_number"] = _find_token_bbox(ref_val, lines, page_fallback)
    if date_raw:
        field_bboxes["doc_date"] = _find_token_bbox(date_raw, lines, page_fallback)
    if party_name:
        field_bboxes["party_name"] = _find_token_bbox(party_name, lines, page_fallback)

    primary_bbox = (
        field_bboxes.get("total_amount")
        or field_bboxes.get("ref_number")
        or page_fallback
    )
    mean_conf = sum(float(ln.get("confidence") or 1.0) for ln in lines) / len(lines)

    cat = "tax_challan" if ("challan" in full_text.lower() or "bsr" in full_text.lower()) else "gst_invoice"
    if doc_type == "itr":
        cat = "income_summary"
    elif doc_type == "ledger":
        cat = "ledger_entry"

    return {
        "id": str(uuid.uuid4()),
        "doc_id": doc_id,
        "page_number": page_number,
        "entry_index": 0,
        "category": cat,
        "party_name": party_name,
        "pan": pan_val,
        "tan": tan_val,
        "gstin": gstin_val,
        "ref_number": ref_val,
        "doc_date": date_norm,
        "tds_section": tds_val,
        "taxable_amount": taxable_amt,
        "tax_amount": tax_amt,
        "total_amount": total_amt,
        "raw_snippet": full_text[:450].replace("\n", " | "),
        "confidence": round(mean_conf, 3),
        "engine_used": mode,
        "bbox": primary_bbox,
        "field_bboxes": field_bboxes,
    }


def extract_entities_from_page(
    page_data: Dict[str, Any], doc_type: str
) -> List[Dict[str, Any]]:
    """
    Extract structured tax & accounting entities from OCR/PDF lines while preserving
    exact per-field bounding boxes for click-to-source verification.
    """
    lines = page_data.get("lines") or []
    doc_id = page_data["doc_id"]
    page_number = page_data["page_number"]
    mode = page_data.get("mode", "digital_pdf")

    if not lines:
        return []

    rows = _group_lines_into_rows(lines)
    entities: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        ent = _parse_single_line_or_row(row, doc_id, page_number, idx, doc_type, mode)
        if ent is not None:
            entities.append(ent)

    # Also synthesize a consolidated document entry for handwritten bills / receipts / single challans
    # when row-level parsing yielded partial line items or missed header/footer linkage
    distinct_refs = {e.get("ref_number") for e in entities if e.get("ref_number")}
    if len(entities) <= 1 or (doc_type in ("invoice", "itr", "other") and len(distinct_refs) <= 1):
        card = _synthesize_single_document_card(lines, doc_id, page_number, doc_type, mode)
        if card is not None:
            is_dup = (
                len(entities) == 1
                and entities[0].get("total_amount") == card.get("total_amount")
                and (entities[0].get("ref_number") == card.get("ref_number") or not card.get("ref_number"))
                and (entities[0].get("gstin") == card.get("gstin") or not card.get("gstin"))
            )
            if not is_dup:
                if doc_type in ("invoice", "other") and (card.get("gstin") or card.get("ref_number") or card.get("total_amount")):
                    card["entry_index"] = 0
                    entities = [card]
                else:
                    card["entry_index"] = len(entities)
                    entities.append(card)

    # General fallback for handwritten notes / non-financial documents so entries remain
    # inspectable and clickable in the Source Viewer instead of showing 0 entries.
    if not entities and doc_type in ("other", ""):
        for idx, row in enumerate(rows[:60]):
            txt = " ".join(ln["text"] for ln in row).strip()
            if len(txt) < 4:
                continue
            row_bbox = _union_bbox([ln["bbox"] for ln in row])
            mean_conf = sum(float(ln.get("confidence") or 1.0) for ln in row) / len(row)
            key_val = ""
            if ":" in txt:
                left, right = txt.split(":", 1)
                if 2 <= len(left.strip()) <= 35 and right.strip():
                    key_val = left.strip()
            elif "-" in txt and txt.index("-") < 32:
                left, right = txt.split("-", 1)
                if 2 <= len(left.strip()) <= 30 and right.strip():
                    key_val = left.strip()
            entities.append(
                {
                    "id": str(uuid.uuid4()),
                    "doc_id": doc_id,
                    "page_number": page_number,
                    "entry_index": idx,
                    "category": "general_field",
                    "party_name": key_val or txt[:48],
                    "pan": "",
                    "tan": "",
                    "gstin": "",
                    "ref_number": f"Line {idx + 1}",
                    "doc_date": "",
                    "tds_section": "",
                    "taxable_amount": None,
                    "tax_amount": None,
                    "total_amount": None,
                    "raw_snippet": txt[:500],
                    "confidence": round(mean_conf, 3),
                    "engine_used": mode,
                    "bbox": row_bbox,
                    "field_bboxes": {"party_name": row_bbox},
                }
            )

    return entities
