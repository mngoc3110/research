"""Firebase Admin SDK persistence helper (supports Standard and Enterprise Firestore)."""

from __future__ import annotations

import json
from typing import Any

from tqdm.auto import tqdm

from .config import Settings
from .schemas import RadarItem, ResearchReport
from .store import deterministic_id

__all__ = ["FirestoreStore", "deterministic_id"]


class FirestoreStore:
    """Wrapper for Cloud Firestore operations from GitHub Actions or local backend."""

    def __init__(self, settings: Settings) -> None:
        try:
            import firebase_admin
            from firebase_admin import credentials, firestore
        except ImportError as exc:  # pragma: no cover - optional when using sqlite backend
            raise RuntimeError(
                "firebase-admin chưa được cài đặt. Hãy dùng STORAGE_BACKEND=sqlite hoặc cài requirements.txt."
            ) from exc

        self._firestore = firestore
        self.settings = settings
        if not firebase_admin._apps:
            cred = self._build_credentials(settings, credentials)
            firebase_admin.initialize_app(cred)

        db_id = settings.firestore_database_id
        if db_id:
            self.db = firestore.client(database_id=db_id)
        else:
            self.db = firestore.client()

    @staticmethod
    def _build_credentials(settings: Settings, credentials_mod: Any) -> Any:
        if settings.firebase_service_account_json:
            info = json.loads(settings.firebase_service_account_json)
            return credentials_mod.Certificate(info)
        if settings.google_application_credentials:
            return credentials_mod.Certificate(settings.google_application_credentials)
        raise RuntimeError(
            "Thiếu FIREBASE_SERVICE_ACCOUNT_JSON hoặc GOOGLE_APPLICATION_CREDENTIALS. "
            "Hãy chạy với --dry-run hoặc STORAGE_BACKEND=sqlite."
        )

    def upsert_radar_items(self, items: list[RadarItem]) -> int:
        """Upsert radar items into `radar_items` collection with progress bar."""
        count = 0
        col = self.db.collection("radar_items")
        for item in tqdm(items, desc="Đội 1: Lưu Firestore radar_items", unit="item"):
            col.document(item.itemId).set(item.model_dump(), merge=True)
            count += 1
        return count

    def save_research_report(self, report: ResearchReport) -> str:
        """Persist a completed research report into `research_reports`."""
        ref = self.db.collection("research_reports").document(report.reportId)
        ref.set(report.model_dump())
        return report.reportId

    def list_recent_report_topics(self, limit: int = 10) -> list[str]:
        """Return recent report topics to avoid daily duplication."""
        docs = (
            self.db.collection("research_reports")
            .order_by("createdAt", direction=self._firestore.Query.DESCENDING)
            .limit(limit)
            .stream()
        )
        topics: list[str] = []
        for doc in docs:
            data = doc.to_dict() or {}
            if data.get("topic"):
                topics.append(str(data["topic"]))
        return topics

    def fetch_pending_requests(self, limit: int = 3) -> list[dict[str, Any]]:
        """Poll oldest pending user research requests triggered from the phone PWA."""
        from google.cloud.firestore_v1 import FieldFilter

        query = (
            self.db.collection("research_requests")
            .where(filter=FieldFilter("status", "==", "pending"))
            .order_by("createdAt", direction=self._firestore.Query.ASCENDING)
            .limit(limit)
        )
        out: list[dict[str, Any]] = []
        for doc in query.stream():
            data = doc.to_dict() or {}
            data["id"] = doc.id
            out.append(data)
        return out

    def update_request_status(
        self,
        req_id: str,
        status: str,
        report_id: str | None = None,
        error: str | None = None,
    ) -> None:
        """Transition request status in `research_requests`."""
        payload: dict[str, Any] = {
            "status": status,
            "updatedAt": self._firestore.SERVER_TIMESTAMP,
        }
        if report_id:
            payload["reportId"] = report_id
        if error:
            payload["error"] = error[:300]
        self.db.collection("research_requests").document(req_id).update(payload)

    def update_system_meta(self, doc_id: str, payload: dict[str, Any]) -> None:
        """Record latest heartbeat and stats in `system_meta/{doc_id}`."""
        self.db.collection("system_meta").document(doc_id).set(payload, merge=True)
