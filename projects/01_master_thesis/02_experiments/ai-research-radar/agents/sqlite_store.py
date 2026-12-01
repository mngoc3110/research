"""Thread-safe self-hosted SQLite persistence store for AI Research Radar."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import RadarItem, ResearchReport


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class SQLiteStore:
    """Thread-safe SQLite store mirroring FirestoreStore plus web API queries."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS radar_items (
                item_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                summary_vi TEXT NOT NULL,
                why_it_matters TEXT NOT NULL,
                category TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                relevance_score INTEGER NOT NULL,
                source TEXT NOT NULL,
                url TEXT NOT NULL,
                metrics_text TEXT NOT NULL,
                published_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_radar_items_published_at
                ON radar_items (published_at DESC);

            CREATE TABLE IF NOT EXISTS research_reports (
                report_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                focus TEXT NOT NULL,
                depth TEXT NOT NULL,
                executive_summary TEXT NOT NULL,
                professor_analysis TEXT NOT NULL,
                engineer_analysis TEXT NOT NULL,
                reviewer_critique TEXT NOT NULL,
                synthesis_actions_json TEXT NOT NULL,
                cited_papers_json TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                request_id TEXT,
                created_at TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'daily',
                excluded_existing_count INTEGER NOT NULL DEFAULT 0,
                candidates_scanned INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_research_reports_created_at
                ON research_reports (created_at DESC);

            CREATE TABLE IF NOT EXISTS research_requests (
                id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                focus TEXT NOT NULL,
                depth TEXT NOT NULL,
                status TEXT NOT NULL,
                requested_by TEXT NOT NULL,
                report_id TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_research_requests_status_created
                ON research_requests (status, created_at);

            CREATE TABLE IF NOT EXISTS bookmarks (
                doc_id TEXT PRIMARY KEY,
                item_type TEXT NOT NULL,
                item_id TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                saved_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_bookmarks_saved_at
                ON bookmarks (saved_at DESC);

            CREATE TABLE IF NOT EXISTS system_meta (
                doc_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._ensure_report_columns()
        self._conn.commit()

    def _ensure_report_columns(self) -> None:
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(research_reports)").fetchall()
        }
        migrations = (
            ("mode", "TEXT NOT NULL DEFAULT 'daily'"),
            ("excluded_existing_count", "INTEGER NOT NULL DEFAULT 0"),
            ("candidates_scanned", "INTEGER NOT NULL DEFAULT 0"),
        )
        for col_name, col_def in migrations:
            if col_name not in cols:
                self._conn.execute(f"ALTER TABLE research_reports ADD COLUMN {col_name} {col_def}")

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        with self._lock:
            self._conn.close()

    # --- Agent Pipeline Methods (FirestoreStore-compatible interface) ---

    def upsert_radar_items(self, items: list[RadarItem]) -> int:
        """Upsert radar items into SQLite `radar_items` table."""
        count = 0
        with self._lock:
            for item in items:
                self._conn.execute(
                    """
                    INSERT INTO radar_items (
                        item_id, title, summary_vi, why_it_matters, category,
                        tags_json, relevance_score, source, url, metrics_text,
                        published_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(item_id) DO UPDATE SET
                        title = excluded.title,
                        summary_vi = excluded.summary_vi,
                        why_it_matters = excluded.why_it_matters,
                        category = excluded.category,
                        tags_json = excluded.tags_json,
                        relevance_score = excluded.relevance_score,
                        source = excluded.source,
                        url = excluded.url,
                        metrics_text = excluded.metrics_text,
                        published_at = excluded.published_at,
                        created_at = excluded.created_at
                    """,
                    (
                        item.itemId,
                        item.title,
                        item.summary_vi,
                        item.why_it_matters,
                        item.category,
                        json.dumps(item.tags, ensure_ascii=False),
                        int(item.relevance_score),
                        item.source,
                        item.url,
                        item.metrics_text,
                        item.publishedAt,
                        item.createdAt,
                    ),
                )
                count += 1
            self._conn.commit()
        return count

    def save_research_report(self, report: ResearchReport) -> str:
        """Persist or update a completed research report into `research_reports`."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO research_reports (
                    report_id, topic, focus, depth, executive_summary,
                    professor_analysis, engineer_analysis, reviewer_critique,
                    synthesis_actions_json, cited_papers_json, tags_json,
                    request_id, created_at, mode, excluded_existing_count, candidates_scanned
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(report_id) DO UPDATE SET
                    topic = excluded.topic,
                    focus = excluded.focus,
                    depth = excluded.depth,
                    executive_summary = excluded.executive_summary,
                    professor_analysis = excluded.professor_analysis,
                    engineer_analysis = excluded.engineer_analysis,
                    reviewer_critique = excluded.reviewer_critique,
                    synthesis_actions_json = excluded.synthesis_actions_json,
                    cited_papers_json = excluded.cited_papers_json,
                    tags_json = excluded.tags_json,
                    request_id = excluded.request_id,
                    created_at = excluded.created_at,
                    mode = excluded.mode,
                    excluded_existing_count = excluded.excluded_existing_count,
                    candidates_scanned = excluded.candidates_scanned
                """,
                (
                    report.reportId,
                    report.topic,
                    report.focus,
                    report.depth,
                    report.executive_summary,
                    report.professor_analysis,
                    report.engineer_analysis,
                    report.reviewer_critique,
                    json.dumps(report.synthesis_actions, ensure_ascii=False),
                    json.dumps([cp.model_dump() for cp in report.cited_papers], ensure_ascii=False),
                    json.dumps(report.tags, ensure_ascii=False),
                    report.requestId,
                    report.createdAt,
                    report.mode,
                    int(report.excluded_existing_count or 0),
                    int(report.candidates_scanned or 0),
                ),
            )
            self._conn.commit()
        return report.reportId

    def list_previously_cited_papers(self, limit_reports: int = 12) -> tuple[set[str], list[str]]:
        """Return previously recommended paper URLs and titles from recent reports."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT cited_papers_json FROM research_reports ORDER BY created_at DESC LIMIT ?",
                (limit_reports,),
            ).fetchall()
        urls: set[str] = set()
        titles: list[str] = []
        for row in rows:
            try:
                items = json.loads(row["cited_papers_json"] or "[]")
            except json.JSONDecodeError:
                continue
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                u = str(it.get("url") or "").strip()
                t = str(it.get("title") or "").strip()
                if u:
                    urls.add(u)
                if t:
                    titles.append(t)
        return urls, titles

    def list_recent_report_topics(self, limit: int = 10) -> list[str]:
        """Return recent report topics ordered newest-first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT topic FROM research_reports ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [str(r["topic"]) for r in rows if r["topic"]]

    def fetch_pending_requests(self, limit: int = 3) -> list[dict[str, Any]]:
        """Poll oldest pending user research requests."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, topic, focus, depth, status, requested_by, report_id, error, created_at, updated_at
                FROM research_requests
                WHERE status = 'pending'
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_request(r) for r in rows]

    def update_request_status(
        self,
        req_id: str,
        status: str,
        report_id: str | None = None,
        error: str | None = None,
    ) -> None:
        """Transition request status cleanly."""
        now_iso = _utc_now_iso()
        err_text = error[:300] if error else None
        with self._lock:
            self._conn.execute(
                """
                UPDATE research_requests
                SET status = ?,
                    report_id = COALESCE(?, report_id),
                    error = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (status, report_id, err_text, now_iso, req_id),
            )
            self._conn.commit()

    def update_system_meta(self, doc_id: str, payload: dict[str, Any]) -> None:
        """Merge-upsert metadata dictionary under `system_meta/{doc_id}`."""
        now_iso = _utc_now_iso()
        with self._lock:
            existing = self.get_system_meta(doc_id)
            merged = {**existing, **payload}
            self._conn.execute(
                """
                INSERT INTO system_meta (doc_id, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (doc_id, json.dumps(merged, ensure_ascii=False), now_iso),
            )
            self._conn.commit()

    # --- Web API Methods ---

    def list_radar_items(self, limit: int = 80) -> list[dict[str, Any]]:
        """List radar items formatted identically to Firestore schema."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT item_id, title, summary_vi, why_it_matters, category,
                       tags_json, relevance_score, source, url, metrics_text,
                       published_at, created_at
                FROM radar_items
                ORDER BY published_at DESC, created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "itemId": r["item_id"],
                "title": r["title"],
                "summary_vi": r["summary_vi"],
                "why_it_matters": r["why_it_matters"],
                "category": r["category"],
                "tags": json.loads(r["tags_json"] or "[]"),
                "relevance_score": int(r["relevance_score"]),
                "source": r["source"],
                "url": r["url"],
                "metrics_text": r["metrics_text"],
                "publishedAt": r["published_at"],
                "createdAt": r["created_at"],
            }
            for r in rows
        ]

    def list_reports(self, limit: int = 40) -> list[dict[str, Any]]:
        """List research reports ordered newest-first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT report_id, topic, focus, depth, executive_summary,
                       professor_analysis, engineer_analysis, reviewer_critique,
                       synthesis_actions_json, cited_papers_json, tags_json,
                       request_id, created_at, mode, excluded_existing_count, candidates_scanned
                FROM research_reports
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "reportId": r["report_id"],
                "topic": r["topic"],
                "focus": r["focus"],
                "depth": r["depth"],
                "executive_summary": r["executive_summary"],
                "professor_analysis": r["professor_analysis"],
                "engineer_analysis": r["engineer_analysis"],
                "reviewer_critique": r["reviewer_critique"],
                "synthesis_actions": json.loads(r["synthesis_actions_json"] or "[]"),
                "cited_papers": json.loads(r["cited_papers_json"] or "[]"),
                "tags": json.loads(r["tags_json"] or "[]"),
                "requestId": r["request_id"],
                "createdAt": r["created_at"],
                "mode": r["mode"],
                "excluded_existing_count": int(r["excluded_existing_count"] or 0),
                "candidates_scanned": int(r["candidates_scanned"] or 0),
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_request(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "topic": r["topic"],
            "focus": r["focus"],
            "depth": r["depth"],
            "status": r["status"],
            "requestedBy": r["requested_by"],
            "reportId": r["report_id"],
            "error": r["error"],
            "createdAt": r["created_at"],
            "updatedAt": r["updated_at"],
        }

    def list_requests(self, limit: int = 30) -> list[dict[str, Any]]:
        """List user research requests ordered newest-first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, topic, focus, depth, status, requested_by, report_id, error, created_at, updated_at
                FROM research_requests
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_request(r) for r in rows]

    def create_request(self, topic: str, focus: str, depth: str, requested_by: str) -> dict[str, Any]:
        """Enqueue a new research request with status `pending`."""
        req_id = uuid.uuid4().hex[:20]
        now_iso = _utc_now_iso()
        clean_depth = "quick" if depth == "quick" else "deep"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO research_requests (
                    id, topic, focus, depth, status, requested_by, report_id, error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', ?, NULL, NULL, ?, ?)
                """,
                (req_id, topic.strip()[:300], focus.strip()[:200], clean_depth, requested_by, now_iso, now_iso),
            )
            self._conn.commit()
        return {
            "id": req_id,
            "topic": topic.strip()[:300],
            "focus": focus.strip()[:200],
            "depth": clean_depth,
            "status": "pending",
            "requestedBy": requested_by,
            "reportId": None,
            "error": None,
            "createdAt": now_iso,
            "updatedAt": now_iso,
        }

    def delete_request(self, req_id: str) -> bool:
        """Delete a request only when its status is `pending` or `failed`."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM research_requests WHERE id = ? AND status IN ('pending', 'failed')",
                (req_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def request_exists(self, req_id: str) -> bool:
        """Check whether a request ID exists regardless of status."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM research_requests WHERE id = ?",
                (req_id,),
            ).fetchone()
            return row is not None

    def recover_stuck_requests(self) -> int:
        """Reset requests left in `running` state after a process restart back to `pending`."""
        now_iso = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE research_requests
                SET status = 'pending', updated_at = ?
                WHERE status = 'running'
                """,
                (now_iso,),
            )
            self._conn.commit()
            return cur.rowcount

    def list_bookmarks(self, limit: int = 200) -> list[str]:
        """Return saved bookmark composite IDs (`{itemType}_{itemId}`)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_id FROM bookmarks ORDER BY saved_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [str(r["doc_id"]) for r in rows]

    def toggle_bookmark(self, item_type: str, item_id: str, title: str, url: str) -> bool:
        """Toggle a bookmark; returns True if now saved, False if removed."""
        doc_id = f"{item_type}_{item_id}"
        now_iso = _utc_now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT 1 FROM bookmarks WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if existing:
                self._conn.execute("DELETE FROM bookmarks WHERE doc_id = ?", (doc_id,))
                self._conn.commit()
                return False
            self._conn.execute(
                """
                INSERT INTO bookmarks (doc_id, item_type, item_id, title, url, saved_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_id, item_type, str(item_id)[:128], str(title or "Đã lưu")[:300], str(url or "")[:1000], now_iso),
            )
            self._conn.commit()
            return True

    def get_system_meta(self, doc_id: str) -> dict[str, Any]:
        """Return parsed metadata dictionary for `doc_id` or empty dict."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM system_meta WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        if not row:
            return {}
        try:
            data = json.loads(row["payload_json"])
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def get_counts(self) -> dict[str, int]:
        """Return item counts for health/monitoring endpoints."""
        with self._lock:
            radar_count = int(self._conn.execute("SELECT COUNT(*) FROM radar_items").fetchone()[0])
            report_count = int(self._conn.execute("SELECT COUNT(*) FROM research_reports").fetchone()[0])
            pending_count = int(
                self._conn.execute("SELECT COUNT(*) FROM research_requests WHERE status IN ('pending', 'running')").fetchone()[0]
            )
            bookmark_count = int(self._conn.execute("SELECT COUNT(*) FROM bookmarks").fetchone()[0])
        return {
            "radarItems": radar_count,
            "reports": report_count,
            "pendingRequests": pending_count,
            "bookmarks": bookmark_count,
        }
