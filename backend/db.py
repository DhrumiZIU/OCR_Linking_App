import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class Database:
    """Thread-safe SQLite store with FTS5 indexing for documents, pages, entities, and reconciliations."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=15000;")
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    doc_type TEXT NOT NULL DEFAULT 'other',
                    mime_type TEXT NOT NULL DEFAULT '',
                    total_pages INTEGER NOT NULL DEFAULT 0,
                    processed_pages INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'queued',
                    error_message TEXT DEFAULT '',
                    file_hash TEXT DEFAULT '',
                    summary_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    mode TEXT NOT NULL DEFAULT 'digital_pdf',
                    blur_score REAL NOT NULL DEFAULT 100.0,
                    contrast_score REAL NOT NULL DEFAULT 50.0,
                    skew_angle REAL NOT NULL DEFAULT 0.0,
                    mean_confidence REAL NOT NULL DEFAULT 1.0,
                    enhanced_used INTEGER NOT NULL DEFAULT 0,
                    ai_fallback_used INTEGER NOT NULL DEFAULT 0,
                    image_path TEXT DEFAULT '',
                    enhanced_image_path TEXT DEFAULT '',
                    raw_text TEXT NOT NULL DEFAULT '',
                    lines_json TEXT NOT NULL DEFAULT '[]',
                    UNIQUE(doc_id, page_number)
                );

                CREATE INDEX IF NOT EXISTS idx_pages_doc_page ON pages(doc_id, page_number);

                CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
                    doc_id UNINDEXED,
                    page_number UNINDEXED,
                    raw_text
                );

                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    entry_index INTEGER NOT NULL DEFAULT 0,
                    category TEXT NOT NULL DEFAULT 'general_field',
                    party_name TEXT DEFAULT '',
                    pan TEXT DEFAULT '',
                    tan TEXT DEFAULT '',
                    gstin TEXT DEFAULT '',
                    ref_number TEXT DEFAULT '',
                    doc_date TEXT DEFAULT '',
                    tds_section TEXT DEFAULT '',
                    taxable_amount REAL,
                    tax_amount REAL,
                    total_amount REAL,
                    raw_snippet TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    engine_used TEXT NOT NULL DEFAULT 'digital_pdf',
                    bbox_json TEXT NOT NULL DEFAULT '{}',
                    field_bboxes_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_entities_doc ON entities(doc_id);
                CREATE INDEX IF NOT EXISTS idx_entities_doc_page ON entities(doc_id, page_number);

                CREATE TABLE IF NOT EXISTS reconciliations (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    target_doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    stats_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reconciliation_items (
                    id TEXT PRIMARY KEY,
                    recon_id TEXT NOT NULL REFERENCES reconciliations(id) ON DELETE CASCADE,
                    source_entity_id TEXT REFERENCES entities(id) ON DELETE SET NULL,
                    target_entity_id TEXT REFERENCES entities(id) ON DELETE SET NULL,
                    match_status TEXT NOT NULL,
                    match_score REAL NOT NULL DEFAULT 0.0,
                    amount_diff REAL NOT NULL DEFAULT 0.0,
                    match_reasons_json TEXT NOT NULL DEFAULT '[]'
                );

                CREATE INDEX IF NOT EXISTS idx_recon_items_recon ON reconciliation_items(recon_id);

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

            defaults = {
                "local_vlm_enabled": "true",
                "local_vlm_model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
                "hybrid_ai_enabled": "false",
                "ai_provider": "gemini",
                "ai_api_key": "",
                "ai_model": "gemini-2.5-flash",
                "ai_base_url": "",
                "blur_threshold": "110.0",
                "confidence_threshold": "0.75",
            }
            for k, v in defaults.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v)
                )

    def get_settings(self) -> Dict[str, Any]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
        raw = {r["key"]: r["value"] for r in rows}
        return {
            "local_vlm_enabled": raw.get("local_vlm_enabled", "true").lower() == "true",
            "local_vlm_model": raw.get("local_vlm_model", "mlx-community/Qwen3-VL-2B-Instruct-4bit"),
            "hybrid_ai_enabled": raw.get("hybrid_ai_enabled", "false").lower() == "true",
            "ai_provider": raw.get("ai_provider", "gemini"),
            "ai_api_key": raw.get("ai_api_key", ""),
            "ai_model": raw.get("ai_model", "gemini-2.5-flash"),
            "ai_base_url": raw.get("ai_base_url", ""),
            "blur_threshold": float(raw.get("blur_threshold", "110.0")),
            "confidence_threshold": float(raw.get("confidence_threshold", "0.75")),
        }

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self.connect() as conn:
            for k, v in updates.items():
                val_str = str(v).lower() if isinstance(v, bool) else str(v)
                conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (k, val_str),
                )
        return self.get_settings()

    def insert_document(self, doc: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, stored_path, doc_type, mime_type,
                    total_pages, processed_pages, status, error_message,
                    file_hash, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["id"],
                    doc["filename"],
                    doc["stored_path"],
                    doc.get("doc_type", "other"),
                    doc.get("mime_type", ""),
                    doc.get("total_pages", 0),
                    doc.get("processed_pages", 0),
                    doc.get("status", "queued"),
                    doc.get("error_message", ""),
                    doc.get("file_hash", ""),
                    json.dumps(doc.get("summary", {})),
                    doc["created_at"],
                ),
            )

    def update_document_progress(
        self,
        doc_id: str,
        *,
        total_pages: Optional[int] = None,
        processed_pages: Optional[int] = None,
        status: Optional[str] = None,
        error_message: Optional[str] = None,
        doc_type: Optional[str] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        fields = []
        values: List[Any] = []
        if total_pages is not None:
            fields.append("total_pages = ?")
            values.append(total_pages)
        if processed_pages is not None:
            fields.append("processed_pages = ?")
            values.append(processed_pages)
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        if doc_type is not None:
            fields.append("doc_type = ?")
            values.append(doc_type)
        if summary is not None:
            fields.append("summary_json = ?")
            values.append(json.dumps(summary))
        if not fields:
            return
        values.append(doc_id)
        with self.connect() as conn:
            conn.execute(
                f"UPDATE documents SET {', '.join(fields)} WHERE id = ?", values
            )

    def upsert_page(self, page: Dict[str, Any]) -> None:
        self.upsert_pages_batch([page])

    def upsert_pages_batch(self, pages: List[Dict[str, Any]]) -> None:
        if not pages:
            return
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO pages (
                    doc_id, page_number, width, height, mode,
                    blur_score, contrast_score, skew_angle, mean_confidence,
                    enhanced_used, ai_fallback_used, image_path,
                    enhanced_image_path, raw_text, lines_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id, page_number) DO UPDATE SET
                    width=excluded.width,
                    height=excluded.height,
                    mode=excluded.mode,
                    blur_score=excluded.blur_score,
                    contrast_score=excluded.contrast_score,
                    skew_angle=excluded.skew_angle,
                    mean_confidence=excluded.mean_confidence,
                    enhanced_used=excluded.enhanced_used,
                    ai_fallback_used=excluded.ai_fallback_used,
                    image_path=excluded.image_path,
                    enhanced_image_path=excluded.enhanced_image_path,
                    raw_text=excluded.raw_text,
                    lines_json=excluded.lines_json
                """,
                [
                    (
                        page["doc_id"],
                        page["page_number"],
                        page.get("width", 0),
                        page.get("height", 0),
                        page.get("mode", "digital_pdf"),
                        page.get("blur_score", 100.0),
                        page.get("contrast_score", 50.0),
                        page.get("skew_angle", 0.0),
                        page.get("mean_confidence", 1.0),
                        1 if page.get("enhanced_used") else 0,
                        1 if page.get("ai_fallback_used") else 0,
                        page.get("image_path", ""),
                        page.get("enhanced_image_path", ""),
                        page.get("raw_text", ""),
                        json.dumps(page.get("lines", [])),
                    )
                    for page in pages
                ],
            )
            conn.executemany(
                "DELETE FROM pages_fts WHERE doc_id = ? AND page_number = ?",
                [(page["doc_id"], page["page_number"]) for page in pages],
            )
            conn.executemany(
                "INSERT INTO pages_fts (doc_id, page_number, raw_text) VALUES (?, ?, ?)",
                [
                    (page["doc_id"], page["page_number"], page.get("raw_text", ""))
                    for page in pages
                ],
            )

    def delete_page_entities(self, doc_id: str, page_number: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM entities WHERE doc_id = ? AND page_number = ?",
                (doc_id, page_number),
            )

    def insert_entities_batch(self, entities: List[Dict[str, Any]]) -> None:
        if not entities:
            return
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO entities (
                    id, doc_id, page_number, entry_index, category,
                    party_name, pan, tan, gstin, ref_number, doc_date,
                    tds_section, taxable_amount, tax_amount, total_amount,
                    raw_snippet, confidence, engine_used, bbox_json, field_bboxes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        e["id"],
                        e["doc_id"],
                        e["page_number"],
                        e.get("entry_index", 0),
                        e.get("category", "general_field"),
                        e.get("party_name", ""),
                        e.get("pan", ""),
                        e.get("tan", ""),
                        e.get("gstin", ""),
                        e.get("ref_number", ""),
                        e.get("doc_date", ""),
                        e.get("tds_section", ""),
                        e.get("taxable_amount"),
                        e.get("tax_amount"),
                        e.get("total_amount"),
                        e.get("raw_snippet", ""),
                        e.get("confidence", 1.0),
                        e.get("engine_used", "digital_pdf"),
                        json.dumps(e.get("bbox", {})),
                        json.dumps(e.get("field_bboxes", {})),
                    )
                    for e in entities
                ],
            )

    def list_documents(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*,
                       (SELECT COUNT(*) FROM entities e WHERE e.doc_id = d.id) AS entity_count
                FROM documents d
                ORDER BY d.created_at DESC
                """
            ).fetchall()
        return [self._doc_row(r) for r in rows]

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT d.*,
                       (SELECT COUNT(*) FROM entities e WHERE e.doc_id = d.id) AS entity_count
                FROM documents d WHERE d.id = ?
                """,
                (doc_id,),
            ).fetchone()
        return self._doc_row(row) if row else None

    def delete_document(self, doc_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM pages_fts WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def get_page(self, doc_id: str, page_number: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM pages WHERE doc_id = ? AND page_number = ?",
                (doc_id, page_number),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["enhanced_used"] = bool(d["enhanced_used"])
        d["ai_fallback_used"] = bool(d["ai_fallback_used"])
        d["lines"] = json.loads(d.pop("lines_json") or "[]")
        return d

    def list_pages_meta(self, doc_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT page_number, width, height, mode, blur_score,
                       contrast_score, skew_angle, mean_confidence,
                       enhanced_used, ai_fallback_used
                FROM pages WHERE doc_id = ? ORDER BY page_number ASC
                """,
                (doc_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["enhanced_used"] = bool(d["enhanced_used"])
            d["ai_fallback_used"] = bool(d["ai_fallback_used"])
            out.append(d)
        return out

    def get_pages_sheet(
        self,
        doc_id: str,
        page_from: int = 1,
        page_to: int = 50,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses = ["doc_id = ?", "page_number >= ?", "page_number <= ?"]
        params: List[Any] = [doc_id, page_from, page_to]
        if search and search.strip():
            clauses.append("raw_text LIKE ?")
            params.append(f"%{search.strip()}%")
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT page_number, mode, blur_score, mean_confidence,
                       enhanced_used, ai_fallback_used, raw_text, lines_json
                FROM pages
                WHERE {' AND '.join(clauses)}
                ORDER BY page_number ASC
                """,
                params,
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["enhanced_used"] = bool(d["enhanced_used"])
            d["ai_fallback_used"] = bool(d["ai_fallback_used"])
            raw_lines = json.loads(d.pop("lines_json") or "[]")
            d["lines"] = [
                {
                    "text": ln.get("text", ""),
                    "confidence": ln.get("confidence", 1.0),
                    "bbox": ln.get("bbox", {}),
                    "words": ln.get("words", []),
                }
                for ln in raw_lines
            ]
            out.append(d)
        return out

    def update_page_text(
        self, doc_id: str, page_number: int, new_text: str
    ) -> Optional[Dict[str, Any]]:
        page = self.get_page(doc_id, page_number)
        if not page:
            return None
        new_lines_raw = [ln.strip() for ln in new_text.splitlines() if ln.strip()]
        old_lines = page.get("lines") or []
        updated_lines: List[Dict[str, Any]] = []
        for idx, txt in enumerate(new_lines_raw):
            if idx < len(old_lines):
                bbox = old_lines[idx].get("bbox") or {}
            elif old_lines:
                bbox = old_lines[-1].get("bbox") or {}
            else:
                y = min(0.92, 0.05 + idx * 0.04)
                bbox = {"x": 0.05, "y": round(y, 4), "w": 0.9, "h": 0.035}
            tokens = txt.split()
            total_chars = max(1, len(txt))
            words_out: List[Dict[str, Any]] = []
            cursor = 0
            for tok in tokens:
                pos = txt.find(tok, cursor)
                if pos < 0:
                    pos = cursor
                wx = float(bbox.get("x", 0.05)) + (pos / total_chars) * float(bbox.get("w", 0.9))
                ww = max(0.008, (len(tok) / total_chars) * float(bbox.get("w", 0.9)))
                words_out.append(
                    {
                        "text": tok,
                        "bbox": {
                            "x": round(wx, 5),
                            "y": float(bbox.get("y", 0.05)),
                            "w": round(ww, 5),
                            "h": float(bbox.get("h", 0.035)),
                        },
                    }
                )
                cursor = pos + len(tok)
            updated_lines.append({"text": txt, "confidence": 1.0, "bbox": bbox, "words": words_out})

        cleaned_raw = "\n".join(new_lines_raw)
        with self.connect() as conn:
            conn.execute(
                "UPDATE pages SET raw_text = ?, lines_json = ?, mean_confidence = 1.0 WHERE doc_id = ? AND page_number = ?",
                (cleaned_raw, json.dumps(updated_lines), doc_id, page_number),
            )
            conn.execute(
                "DELETE FROM pages_fts WHERE doc_id = ? AND page_number = ?",
                (doc_id, page_number),
            )
            conn.execute(
                "INSERT INTO pages_fts (doc_id, page_number, raw_text) VALUES (?, ?, ?)",
                (doc_id, page_number, cleaned_raw),
            )
        return self.get_page(doc_id, page_number)

    def list_entities(
        self,
        doc_id: Optional[str] = None,
        page_number: Optional[int] = None,
        search: Optional[str] = None,
        limit: int = 2000,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if doc_id:
            clauses.append("e.doc_id = ?")
            params.append(doc_id)
        if page_number is not None:
            clauses.append("e.page_number = ?")
            params.append(page_number)
        if search:
            like = f"%{search.strip()}%"
            clauses.append(
                "(e.party_name LIKE ? OR e.pan LIKE ? OR e.tan LIKE ? OR e.gstin LIKE ? "
                "OR e.ref_number LIKE ? OR e.raw_snippet LIKE ?)"
            )
            params.extend([like] * 6)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT e.*, d.filename AS doc_filename, d.doc_type AS doc_type
                FROM entities e
                JOIN documents d ON d.id = e.doc_id
                {where}
                ORDER BY e.page_number ASC, e.entry_index ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._entity_row(r) for r in rows]

    def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT e.*, d.filename AS doc_filename, d.doc_type AS doc_type
                FROM entities e
                JOIN documents d ON d.id = e.doc_id
                WHERE e.id = ?
                """,
                (entity_id,),
            ).fetchone()
        return self._entity_row(row) if row else None

    def search_text(self, query: str, doc_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        q = query.strip()
        if not q:
            return []
        safe_q = '"' + q.replace('"', '""') + '"'
        with self.connect() as conn:
            if doc_id:
                rows = conn.execute(
                    """
                    SELECT p.doc_id, d.filename, p.page_number,
                           snippet(pages_fts, 2, '[', ']', '...', 18) AS snippet,
                           p.mode, p.mean_confidence
                    FROM pages_fts
                    JOIN pages p ON p.doc_id = pages_fts.doc_id AND p.page_number = pages_fts.page_number
                    JOIN documents d ON d.id = p.doc_id
                    WHERE pages_fts MATCH ? AND pages_fts.doc_id = ?
                    LIMIT ?
                    """,
                    (safe_q, doc_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT p.doc_id, d.filename, p.page_number,
                           snippet(pages_fts, 2, '[', ']', '...', 18) AS snippet,
                           p.mode, p.mean_confidence
                    FROM pages_fts
                    JOIN pages p ON p.doc_id = pages_fts.doc_id AND p.page_number = pages_fts.page_number
                    JOIN documents d ON d.id = p.doc_id
                    WHERE pages_fts MATCH ?
                    LIMIT ?
                    """,
                    (safe_q, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def save_reconciliation(
        self, recon: Dict[str, Any], items: List[Dict[str, Any]]
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO reconciliations (id, name, source_doc_id, target_doc_id, stats_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    recon["id"],
                    recon["name"],
                    recon["source_doc_id"],
                    recon["target_doc_id"],
                    json.dumps(recon["stats"]),
                    recon["created_at"],
                ),
            )
            conn.executemany(
                """
                INSERT INTO reconciliation_items (
                    id, recon_id, source_entity_id, target_entity_id,
                    match_status, match_score, amount_diff, match_reasons_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        it["id"],
                        recon["id"],
                        it.get("source_entity_id"),
                        it.get("target_entity_id"),
                        it["match_status"],
                        it["match_score"],
                        it["amount_diff"],
                        json.dumps(it.get("match_reasons", [])),
                    )
                    for it in items
                ],
            )

    def list_reconciliations(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*,
                       ds.filename AS source_filename, ds.doc_type AS source_doc_type,
                       dt.filename AS target_filename, dt.doc_type AS target_doc_type
                FROM reconciliations r
                JOIN documents ds ON ds.id = r.source_doc_id
                JOIN documents dt ON dt.id = r.target_doc_id
                ORDER BY r.created_at DESC
                """
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["stats"] = json.loads(d.pop("stats_json") or "{}")
            out.append(d)
        return out

    def get_reconciliation(self, recon_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            rec = conn.execute(
                """
                SELECT r.*,
                       ds.filename AS source_filename, ds.doc_type AS source_doc_type,
                       dt.filename AS target_filename, dt.doc_type AS target_doc_type
                FROM reconciliations r
                JOIN documents ds ON ds.id = r.source_doc_id
                JOIN documents dt ON dt.id = r.target_doc_id
                WHERE r.id = ?
                """,
                (recon_id,),
            ).fetchone()
            if not rec:
                return None
            items = conn.execute(
                "SELECT * FROM reconciliation_items WHERE recon_id = ?",
                (recon_id,),
            ).fetchall()

        rec_dict = dict(rec)
        rec_dict["stats"] = json.loads(rec_dict.pop("stats_json") or "{}")

        hydrated_items = []
        for it in items:
            it_d = dict(it)
            it_d["match_reasons"] = json.loads(it_d.pop("match_reasons_json") or "[]")
            it_d["source_entity"] = (
                self.get_entity(it_d["source_entity_id"])
                if it_d["source_entity_id"]
                else None
            )
            it_d["target_entity"] = (
                self.get_entity(it_d["target_entity_id"])
                if it_d["target_entity_id"]
                else None
            )
            hydrated_items.append(it_d)

        rec_dict["items"] = hydrated_items
        return rec_dict

    def _doc_row(self, r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d["summary"] = json.loads(d.pop("summary_json") or "{}")
        return d

    def _entity_row(self, r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d["bbox"] = json.loads(d.pop("bbox_json") or "{}")
        d["field_bboxes"] = json.loads(d.pop("field_bboxes_json") or "{}")
        return d
