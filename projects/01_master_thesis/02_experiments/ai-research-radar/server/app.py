"""Self-hosted FastAPI backend + 24/7 background scheduler for AI Research Radar."""

from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.config import Settings, load_settings
from agents.llm_client import _sanitize_error
from agents.minda_context import load_minda_thesis_context
from agents.sqlite_store import SQLiteStore
from agents.team_radar import run_team_radar
from agents.team_research import process_pending_requests, run_daily_research, run_thesis_hunter

_VN_TZ = timezone(timedelta(hours=7))
_AUTH_CACHE_TTL_SEC = 60.0


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class _AuthVerifier:
    """Verifies owner/teacher JWT against MINDA auth endpoint (with short TTL cache) or static CLI token."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def verify_token(self, token: str) -> tuple[bool, bool, dict[str, Any] | None]:
        """Return (authenticated, authorized, user_dict)."""
        cleaned = (token or "").strip()
        if not cleaned:
            return False, False, None

        static_token = self.settings.radar_access_token
        if static_token and hmac.compare_digest(cleaned, static_token):
            return True, True, {
                "email": self.settings.owner_email,
                "full_name": "Owner",
                "role": "admin",
            }

        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(digest)
            if cached and cached[0] > now:
                data = cached[1]
                return True, self._is_authorized_user(data), self._public_user(data)

        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(
                    self.settings.minda_auth_url,
                    headers={"Authorization": f"Bearer {cleaned}"},
                )
        except Exception:
            return False, False, None

        if resp.status_code != 200:
            with self._lock:
                self._cache.pop(digest, None)
            return False, False, None

        try:
            data = resp.json()
        except ValueError:
            return False, False, None

        if not isinstance(data, dict) or not data.get("is_active", True):
            return False, False, None

        with self._lock:
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[digest] = (now + _AUTH_CACHE_TTL_SEC, data)

        return True, self._is_authorized_user(data), self._public_user(data)

    def _is_authorized_user(self, data: dict[str, Any]) -> bool:
        if not data.get("is_active", True):
            return False
        email = str(data.get("email") or "").strip().lower()
        allowed = {
            e.strip().lower()
            for e in (self.settings.owner_email or "").split(",")
            if e.strip()
        }
        return bool(email) and email in allowed

    @staticmethod
    def _public_user(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "email": str(data.get("email") or ""),
            "full_name": str(data.get("full_name") or ""),
            "role": str(data.get("role") or ""),
        }


class _JobManager:
    """Coordinates Team 1 & Team 2 background jobs and the 24/7 internal scheduler."""

    def __init__(self, store: SQLiteStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings
        self._state_lock = threading.Lock()
        self._radar_lock = threading.Lock()
        self._research_lock = threading.Lock()
        self._radar_running = False
        self._research_running = False
        self._last_radar_error: str | None = None
        self._last_research_error: str | None = None
        self._data_version = 1
        self._stop_event = threading.Event()
        self._scheduler_thread: threading.Thread | None = None
        self._started_at = time.monotonic()

    def bump_version(self) -> int:
        with self._state_lock:
            self._data_version += 1
            return self._data_version

    def snapshot_state(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "radarRunning": self._radar_running,
                "researchRunning": self._research_running,
                "lastRadarError": self._last_radar_error,
                "lastResearchError": self._last_research_error,
            }

    @property
    def data_version(self) -> int:
        with self._state_lock:
            return self._data_version

    def trigger_radar(self, limit: int = 12) -> bool:
        with self._state_lock:
            if self._radar_running:
                return False
            self._radar_running = True
            self._last_radar_error = None

        def _worker() -> None:
            try:
                run_team_radar(limit=limit, store=self.store)
                self.bump_version()
            except Exception as exc:
                safe_msg = _sanitize_error(str(exc), self.settings.gemini_api_keys)
                with self._state_lock:
                    self._last_radar_error = safe_msg
                print(f"[scheduler] Team 1 Radar lỗi: {safe_msg}")
            finally:
                with self._state_lock:
                    self._radar_running = False

        threading.Thread(target=_worker, name="radar-worker", daemon=True).start()
        return True

    def trigger_daily_research(self) -> bool:
        return self.trigger_thesis_hunter()

    def trigger_thesis_hunter(self) -> bool:
        with self._state_lock:
            if self._research_running:
                return False
            self._research_running = True
            self._last_research_error = None

        def _worker() -> None:
            with self._research_lock:
                try:
                    run_thesis_hunter(store=self.store)
                    self.bump_version()
                except Exception as exc:
                    safe_msg = _sanitize_error(str(exc), self.settings.gemini_api_keys)
                    with self._state_lock:
                        self._last_research_error = safe_msg
                    print(f"[scheduler] Team 2 Thesis Hunter lỗi: {safe_msg}")
                finally:
                    with self._state_lock:
                        self._research_running = False

        threading.Thread(target=_worker, name="research-thesis-worker", daemon=True).start()
        return True

    def trigger_pending_requests(self) -> bool:
        with self._state_lock:
            if self._research_running:
                return False
            self._research_running = True
            self._last_research_error = None

        def _worker() -> None:
            with self._research_lock:
                try:
                    while not self._stop_event.is_set():
                        processed = process_pending_requests(store=self.store, limit=3)
                        if processed > 0:
                            self.bump_version()
                        if not self.store.fetch_pending_requests(limit=1):
                            break
                except Exception as exc:
                    safe_msg = _sanitize_error(str(exc), self.settings.gemini_api_keys)
                    with self._state_lock:
                        self._last_research_error = safe_msg
                    print(f"[scheduler] Team 2 Requests lỗi: {safe_msg}")
                finally:
                    with self._state_lock:
                        self._research_running = False

        threading.Thread(target=_worker, name="research-requests-worker", daemon=True).start()
        return True

    def start_scheduler(self) -> None:
        if os.getenv("SCHEDULER_ENABLED", "1").strip() == "0":
            return
        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            return

        def _loop() -> None:
            while not self._stop_event.wait(30.0):
                try:
                    self._tick()
                except Exception as exc:
                    print(f"[scheduler] Tick lỗi: {exc}")

        self._scheduler_thread = threading.Thread(target=_loop, name="radar-scheduler", daemon=True)
        self._scheduler_thread.start()

    def _tick(self) -> None:
        elapsed = time.monotonic() - self._started_at

        # 1. Immediately pick up any pending user requests
        if self.store.fetch_pending_requests(limit=1):
            self.trigger_pending_requests()

        # 2. Team 1 Radar every 3 hours (after 90s startup grace period)
        radar_meta = self.store.get_system_meta("radar_status")
        last_radar = _parse_iso_utc(radar_meta.get("lastRunAt"))
        now_utc = datetime.now(timezone.utc)
        radar_due = (
            (last_radar is None and elapsed >= 90.0)
            or (last_radar is not None and (now_utc - last_radar).total_seconds() >= 10800.0)
        )
        if radar_due:
            self.trigger_radar(limit=12)

        # 3. Team 2 Daily Research Panel at >= 07:30 VN once per day
        now_vn = datetime.now(_VN_TZ)
        if (now_vn.hour, now_vn.minute) >= (7, 30) and elapsed >= 90.0:
            research_meta = self.store.get_system_meta("research_status")
            today_vn = now_vn.strftime("%Y-%m-%d")
            if research_meta.get("lastDailyDateVN") != today_vn:
                self.trigger_daily_research()

    def stop_scheduler(self) -> None:
        self._stop_event.set()
        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            self._scheduler_thread.join(timeout=2.0)


# --- Request / Response Schemas ---


class ToggleBookmarkPayload(BaseModel):
    itemType: Literal["radar", "report"]
    itemId: str = Field(min_length=1, max_length=128)
    title: str = Field(default="Đã lưu", max_length=300)
    url: str = Field(default="", max_length=1000)


class CreateRequestPayload(BaseModel):
    topic: str = Field(min_length=5, max_length=300)
    focus: str = Field(default="", max_length=200)
    depth: Literal["quick", "deep"] = "deep"


# --- App Factory ---


def create_app(
    settings_override: Settings | None = None,
    store_override: SQLiteStore | None = None,
) -> FastAPI:
    active_settings = settings_override or load_settings()
    active_store = store_override or SQLiteStore(active_settings.sqlite_db_path)
    verifier = _AuthVerifier(active_settings)
    jobs = _JobManager(active_store, active_settings)
    thesis_cache_lock = threading.Lock()
    thesis_cache: dict[str, Any] = {"expires": 0.0, "summary": {"synced": False}}

    def _get_thesis_context_summary() -> dict[str, Any]:
        now = time.monotonic()
        with thesis_cache_lock:
            if thesis_cache["expires"] > now:
                return dict(thesis_cache["summary"])

        ctx = load_minda_thesis_context(active_settings)
        if ctx is not None:
            summary: dict[str, Any] = {
                "synced": True,
                "topicTitleVi": ctx.topic_title_vi,
                "existingPaperCount": len(ctx.existing_papers),
                "gapCount": len(ctx.research_gaps),
                "proposedModelName": ctx.proposed_models[0].name if ctx.proposed_models else "",
            }
        else:
            summary = {
                "synced": False,
                "topicTitleVi": "",
                "existingPaperCount": 0,
                "gapCount": 0,
                "proposedModelName": "",
            }
        with thesis_cache_lock:
            thesis_cache["expires"] = now + 300.0
            thesis_cache["summary"] = summary
        return dict(summary)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        recovered = active_store.recover_stuck_requests()
        if recovered:
            print(f"[startup] Khôi phục {recovered} yêu cầu bị gián đoạn về trạng thái chờ.")
        jobs.start_scheduler()
        try:
            yield
        finally:
            jobs.stop_scheduler()
            if store_override is None:
                active_store.close()

    app = FastAPI(title="AI Research Radar API", version="2.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["https://minda.io.vn", "http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _extract_bearer(authorization: Optional[str] = Header(default=None)) -> str:
        if not authorization:
            return ""
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return ""

    def require_owner(token: str = Depends(_extract_bearer)) -> dict[str, Any]:
        authenticated, authorized, user = verifier.verify_token(token)
        if not authenticated or user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Phiên đăng nhập không hợp lệ hoặc đã hết hạn.",
            )
        if not authorized:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Chỉ tài khoản {active_settings.owner_email or 'darber3110@gmail.com'} mới có quyền truy cập AI Research Radar.",
            )
        return user

    @app.get("/api/health")
    def get_health() -> dict[str, Any]:
        radar_meta = active_store.get_system_meta("radar_status")
        research_meta = active_store.get_system_meta("research_status")
        return {
            "status": "ok",
            "counts": active_store.get_counts(),
            "jobs": jobs.snapshot_state(),
            "lastRadarRunAt": radar_meta.get("lastRunAt"),
            "lastResearchRunAt": research_meta.get("lastRunAt"),
        }

    @app.get("/api/auth/me")
    def get_auth_me(token: str = Depends(_extract_bearer)) -> dict[str, Any]:
        authenticated, authorized, user = verifier.verify_token(token)
        return {
            "authenticated": authenticated,
            "authorized": authorized,
            "user": user,
        }

    @app.get("/api/bootstrap")
    def get_bootstrap(_owner: dict[str, Any] = Depends(require_owner)) -> dict[str, Any]:
        radar_meta = active_store.get_system_meta("radar_status")
        research_meta = active_store.get_system_meta("research_status")
        return {
            "version": jobs.data_version,
            "radarItems": active_store.list_radar_items(limit=80),
            "reports": active_store.list_reports(limit=40),
            "requests": active_store.list_requests(limit=30),
            "bookmarks": active_store.list_bookmarks(limit=200),
            "thesisContext": _get_thesis_context_summary(),
            "meta": {
                "radar": radar_meta,
                "research": research_meta,
            },
            "jobs": jobs.snapshot_state(),
        }

    @app.post("/api/bookmarks/toggle")
    def post_toggle_bookmark(
        payload: ToggleBookmarkPayload,
        _owner: dict[str, Any] = Depends(require_owner),
    ) -> dict[str, Any]:
        saved = active_store.toggle_bookmark(
            item_type=payload.itemType,
            item_id=payload.itemId,
            title=payload.title,
            url=payload.url,
        )
        jobs.bump_version()
        return {
            "saved": saved,
            "bookmarks": active_store.list_bookmarks(limit=200),
        }

    @app.post("/api/requests")
    def post_create_request(
        payload: CreateRequestPayload,
        owner: dict[str, Any] = Depends(require_owner),
    ) -> dict[str, Any]:
        topic = payload.topic.strip()
        if len(topic) < 5:
            raise HTTPException(status_code=422, detail="Chủ đề cần tối thiểu 5 ký tự.")
        req_obj = active_store.create_request(
            topic=topic,
            focus=payload.focus.strip(),
            depth=payload.depth,
            requested_by=str(owner.get("email") or active_settings.owner_email),
        )
        jobs.bump_version()
        jobs.trigger_pending_requests()
        return {
            "request": req_obj,
            "jobs": jobs.snapshot_state(),
        }

    @app.delete("/api/requests/{req_id}")
    def delete_request(
        req_id: str,
        _owner: dict[str, Any] = Depends(require_owner),
    ) -> dict[str, Any]:
        if active_store.delete_request(req_id):
            jobs.bump_version()
            return {"deleted": True, "id": req_id}
        if active_store.request_exists(req_id):
            raise HTTPException(status_code=409, detail="Không thể huỷ yêu cầu đang chạy hoặc đã hoàn tất.")
        raise HTTPException(status_code=404, detail="Không tìm thấy yêu cầu.")

    @app.post("/api/jobs/run-radar")
    def post_run_radar(_owner: dict[str, Any] = Depends(require_owner)) -> dict[str, Any]:
        started = jobs.trigger_radar(limit=12)
        return {"started": started, "jobs": jobs.snapshot_state()}

    @app.post("/api/jobs/run-daily-research")
    def post_run_daily_research(_owner: dict[str, Any] = Depends(require_owner)) -> dict[str, Any]:
        started = jobs.trigger_thesis_hunter()
        return {"started": started, "jobs": jobs.snapshot_state()}

    @app.post("/api/jobs/run-thesis-hunter")
    def post_run_thesis_hunter(_owner: dict[str, Any] = Depends(require_owner)) -> dict[str, Any]:
        started = jobs.trigger_thesis_hunter()
        return {"started": started, "jobs": jobs.snapshot_state()}

    return app


app = create_app()
