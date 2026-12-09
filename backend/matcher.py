import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from rapidfuzz import fuzz


def _norm_ref(val: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (val or "").lower())


def _parse_iso_date(val: str) -> Optional[datetime]:
    if not val:
        return None
    try:
        return datetime.strptime(val[:10], "%Y-%m-%d")
    except ValueError:
        return None


def _entity_amount(ent: Dict[str, Any]) -> Optional[float]:
    for k in ("total_amount", "taxable_amount", "tax_amount"):
        v = ent.get(k)
        if v is not None:
            return float(v)
    return None


def _build_target_index(targets: List[Dict[str, Any]]) -> Dict[str, Set[int]]:
    index: Dict[str, Set[int]] = {}
    for idx, t in enumerate(targets):
        for key_field in ("pan", "tan", "gstin"):
            v = (t.get(key_field) or "").strip().upper()
            if v:
                index.setdefault(f"{key_field}:{v}", set()).add(idx)
        ref = _norm_ref(t.get("ref_number") or "")
        if len(ref) >= 3:
            index.setdefault(f"ref:{ref}", set()).add(idx)
            index.setdefault(f"ref4:{ref[-4:]}", set()).add(idx)
        dt = (t.get("doc_date") or "").strip()
        if dt:
            index.setdefault(f"date:{dt}", set()).add(idx)
        amt = _entity_amount(t)
        if amt is not None:
            bucket = int(round(amt))
            index.setdefault(f"amt:{bucket}", set()).add(idx)
            # Coarse 5% bucket for amount mismatch / rounding discovery
            coarse = int(amt // max(100.0, amt * 0.05))
            index.setdefault(f"camt:{coarse}", set()).add(idx)
        party = (t.get("party_name") or "").lower()
        for tok in re.findall(r"[a-z0-9]{3,}", party):
            index.setdefault(f"tok:{tok[:5]}", set()).add(idx)
    return index


def _candidate_indices(
    src: Dict[str, Any], targets: List[Dict[str, Any]], index: Dict[str, Set[int]]
) -> Set[int]:
    if len(targets) <= 250:
        return set(range(len(targets)))

    cands: Set[int] = set()
    for key_field in ("pan", "tan", "gstin"):
        v = (src.get(key_field) or "").strip().upper()
        if v:
            cands |= index.get(f"{key_field}:{v}", set())
    ref = _norm_ref(src.get("ref_number") or "")
    if len(ref) >= 3:
        cands |= index.get(f"ref:{ref}", set())
        cands |= index.get(f"ref4:{ref[-4:]}", set())
    dt = (src.get("doc_date") or "").strip()
    if dt:
        cands |= index.get(f"date:{dt}", set())
    amt = _entity_amount(src)
    if amt is not None:
        bucket = int(round(amt))
        for delta in (-1, 0, 1):
            cands |= index.get(f"amt:{bucket + delta}", set())
        coarse = int(amt // max(100.0, amt * 0.05))
        cands |= index.get(f"camt:{coarse}", set())
    party = (src.get("party_name") or "").lower()
    for tok in re.findall(r"[a-z0-9]{3,}", party):
        cands |= index.get(f"tok:{tok[:5]}", set())
    return cands


def score_pair(
    src: Dict[str, Any], tgt: Dict[str, Any]
) -> Tuple[float, float, List[str], bool]:
    """
    Score similarity between source and target extracted entities.
    Returns (score_0_100, amount_diff, match_reasons, has_identity_anchor).
    """
    score = 0.0
    reasons: List[str] = []
    has_identity = False
    exact_identity = False

    # 1. Reference / Invoice / Challan ID
    s_ref = _norm_ref(src.get("ref_number") or "")
    t_ref = _norm_ref(tgt.get("ref_number") or "")
    if len(s_ref) >= 3 and len(t_ref) >= 3:
        ref_sim = fuzz.ratio(s_ref, t_ref)
        if ref_sim >= 98.0:
            score += 42.0
            reasons.append(f"Ref ID exact match ({src.get('ref_number')})")
            has_identity = True
            exact_identity = True
        elif ref_sim >= 80.0:
            score += 30.0
            reasons.append(f"Ref ID OCR-fuzzy match ({int(ref_sim)}%)")
            has_identity = True

    # 2. Tax IDs: GSTIN / PAN / TAN
    id_matched = False
    for field, label in (("gstin", "GSTIN"), ("pan", "PAN"), ("tan", "TAN")):
        sv = (src.get(field) or "").strip().upper()
        tv = (tgt.get(field) or "").strip().upper()
        if sv and tv:
            sim = fuzz.ratio(sv, tv)
            if sim == 100.0:
                score += 26.0
                reasons.append(f"{label} exact match ({sv})")
                has_identity = True
                exact_identity = True
                id_matched = True
                break
            elif sim >= 85.0:
                score += 17.0
                reasons.append(f"{label} near match ({int(sim)}%)")
                has_identity = True
                id_matched = True
                break
    if not id_matched and (src.get("tds_section") and tgt.get("tds_section")):
        if src["tds_section"] == tgt["tds_section"]:
            score += 6.0
            reasons.append(f"TDS u/s {src['tds_section']}")

    # 3. Party Name fuzzy match
    s_party = (src.get("party_name") or "").strip()
    t_party = (tgt.get("party_name") or "").strip()
    if len(s_party) >= 3 and len(t_party) >= 3:
        p_sim = fuzz.token_set_ratio(s_party.lower(), t_party.lower())
        if p_sim >= 88.0:
            score += 22.0
            reasons.append(f"Party name match ({int(p_sim)}%)")
            has_identity = True
        elif p_sim >= 70.0:
            score += 14.0
            reasons.append(f"Fuzzy party match ({int(p_sim)}%)")
            has_identity = True

    # 4. Document Date
    s_dt = _parse_iso_date(src.get("doc_date") or "")
    t_dt = _parse_iso_date(tgt.get("doc_date") or "")
    exact_date = False
    if s_dt and t_dt:
        day_diff = abs((s_dt - t_dt).days)
        if day_diff == 0:
            score += 10.0
            reasons.append(f"Date exact match ({src.get('doc_date')})")
            exact_date = True
        elif day_diff <= 5:
            score += 5.0
            reasons.append(f"Date within {day_diff}d")

    # 5. Amount Comparison
    s_amt = _entity_amount(src)
    t_amt = _entity_amount(tgt)
    amount_diff = 0.0
    exact_amount = False
    if s_amt is not None and t_amt is not None:
        amount_diff = round(s_amt - t_amt, 2)
        abs_diff = abs(amount_diff)
        if abs_diff <= 1.0:
            score += 30.0
            reasons.append("Amount exact match")
            exact_amount = True
        elif abs_diff <= 10.0:
            score += 22.0
            reasons.append(f"Amount within ₹{abs_diff:.2f} rounding")
        elif abs_diff <= max(150.0, max(s_amt, t_amt) * 0.04):
            score += 10.0
            reasons.append(f"Amount differs by ₹{abs_diff:,.2f}")
        else:
            reasons.append(f"Amount mismatch (diff ₹{abs_diff:,.2f})")

    if exact_date and exact_amount:
        has_identity = True

    capped_score = min(100.0, round(score, 1))
    is_solid = has_identity and (capped_score >= 48.0 or (exact_identity and s_amt is not None and t_amt is not None))
    return capped_score, amount_diff, reasons, is_solid


def reconcile_entities(
    source_entities: List[Dict[str, Any]], target_entities: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Bipartite cross-document reconciliation between source and target extracted entities.
    """
    target_index = _build_target_index(target_entities)
    candidate_edges: List[Tuple[float, int, int, float, List[str]]] = []

    for s_idx, src in enumerate(source_entities):
        cands = _candidate_indices(src, target_entities, target_index)
        for t_idx in cands:
            score, amt_diff, reasons, is_solid = score_pair(src, target_entities[t_idx])
            if is_solid:
                candidate_edges.append((score, s_idx, t_idx, amt_diff, reasons))

    # Greedy optimal matching sorted by highest confidence score
    candidate_edges.sort(key=lambda edge: (-edge[0], abs(edge[3])))

    matched_s: Set[int] = set()
    matched_t: Set[int] = set()
    items: List[Dict[str, Any]] = []

    counts = {
        "exact_match": 0,
        "fuzzy_match": 0,
        "amount_mismatch": 0,
        "missing_in_target": 0,
        "missing_in_source": 0,
    }

    for score, s_idx, t_idx, amt_diff, reasons in candidate_edges:
        if s_idx in matched_s or t_idx in matched_t:
            continue
        matched_s.add(s_idx)
        matched_t.add(t_idx)

        abs_diff = abs(amt_diff)
        if abs_diff > 1.0:
            status = "amount_mismatch"
        elif score >= 82.0:
            status = "exact_match"
        else:
            status = "fuzzy_match"

        counts[status] += 1
        items.append(
            {
                "id": str(uuid.uuid4()),
                "source_entity_id": source_entities[s_idx]["id"],
                "target_entity_id": target_entities[t_idx]["id"],
                "match_status": status,
                "match_score": score,
                "amount_diff": amt_diff,
                "match_reasons": reasons,
            }
        )

    for s_idx, src in enumerate(source_entities):
        if s_idx in matched_s:
            continue
        counts["missing_in_target"] += 1
        s_amt = _entity_amount(src) or 0.0
        items.append(
            {
                "id": str(uuid.uuid4()),
                "source_entity_id": src["id"],
                "target_entity_id": None,
                "match_status": "missing_in_target",
                "match_score": 0.0,
                "amount_diff": round(s_amt, 2),
                "match_reasons": ["Present in source document, not found in target"],
            }
        )

    for t_idx, tgt in enumerate(target_entities):
        if t_idx in matched_t:
            continue
        counts["missing_in_source"] += 1
        t_amt = _entity_amount(tgt) or 0.0
        items.append(
            {
                "id": str(uuid.uuid4()),
                "source_entity_id": None,
                "target_entity_id": tgt["id"],
                "match_status": "missing_in_source",
                "match_score": 0.0,
                "amount_diff": round(-t_amt, 2),
                "match_reasons": ["Present in target document, not found in source"],
            }
        )

    # Sort mismatches & missing items to top or cleanly by status priority
    priority = {
        "amount_mismatch": 0,
        "missing_in_target": 1,
        "missing_in_source": 2,
        "fuzzy_match": 3,
        "exact_match": 4,
    }
    items.sort(key=lambda it: (priority.get(it["match_status"], 9), -it["match_score"]))

    src_total = round(sum(_entity_amount(e) or 0.0 for e in source_entities), 2)
    tgt_total = round(sum(_entity_amount(e) or 0.0 for e in target_entities), 2)

    stats = {
        **counts,
        "total_source": len(source_entities),
        "total_target": len(target_entities),
        "source_total_value": src_total,
        "target_total_value": tgt_total,
        "net_variance": round(src_total - tgt_total, 2),
    }
    return items, stats
