"""Multi-key & fallback-model wrapper over `google-genai` SDK with structured JSON output."""

from __future__ import annotations

import re
import threading
import time
from typing import Callable, Sequence, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_PERMANENT_ERROR_MARKERS = (
    "403",
    "permission_denied",
    "access_denied",
    "consumer_suspended",
    "api_key_invalid",
    "api key not valid",
    "leaked",
    "free tier is not available",
)

_TRANSIENT_ERROR_MARKERS = (
    "429",
    "resource_exhausted",
    "503",
    "unavailable",
    "timed out",
    "timeout",
    "deadline exceeded",
    "connection reset",
)

_MODEL_NOT_FOUND_MARKERS = (
    "404",
    "not_found",
    "is not found for api version",
    "models/",
)

_COOLDOWN_SECONDS = 60.0

_LOCK = threading.Lock()
_QUARANTINED: dict[str, str] = {}
_COOLDOWNS: dict[str, tuple[float, str]] = {}
_RR_INDEX = 0


def reset_key_health_state() -> None:
    """Reset process-wide key quarantine/cooldown state (primarily for unit tests)."""
    global _RR_INDEX
    with _LOCK:
        _QUARANTINED.clear()
        _COOLDOWNS.clear()
        _RR_INDEX = 0


def mask_key(key: str) -> str:
    """Return a masked key preview safe for logs."""
    cleaned = (key or "").strip()
    if not cleaned:
        return "<EMPTY>"
    if len(cleaned) <= 12:
        return f"***(len={len(cleaned)})"
    return f"{cleaned[:6]}...{cleaned[-4:]}"


def _sanitize_error(err_str: str, keys: Sequence[str] = ()) -> str:
    msg = (err_str or "").replace("\n", " ").strip()
    for raw_key in keys:
        if raw_key and len(raw_key) > 6 and raw_key in msg:
            msg = msg.replace(raw_key, mask_key(raw_key))
    return msg[:220]


def _classify_error(err_str: str) -> str:
    lower = (err_str or "").lower()
    if any(marker in lower for marker in _PERMANENT_ERROR_MARKERS):
        return "quarantine"
    if any(marker in lower for marker in _TRANSIENT_ERROR_MARKERS):
        return "cooldown"
    if "404" in lower or "not_found" in lower or "is not found for api version" in lower:
        return "model_not_found"
    return "other"


def _strip_json_fences(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


class GeminiClient:
    """Resilient `google.genai` client with automatic API key quarantine, cooldown rotation, and model fallback."""

    def __init__(
        self,
        api_key: str = "",
        default_model: str = "gemini-2.5-flash",
        lite_model: str = "gemini-2.5-flash-lite",
        api_keys: Sequence[str] = (),
        fallback_models: Sequence[str] = ("gemini-2.5-flash", "gemini-3-flash-preview"),
        client_factory: Callable[[str], genai.Client] | None = None,
    ) -> None:
        merged_keys: list[str] = []
        seen: set[str] = set()
        for candidate in [*api_keys, api_key]:
            cleaned = (candidate or "").strip()
            if cleaned and not cleaned.startswith("your_") and cleaned not in seen:
                seen.add(cleaned)
                merged_keys.append(cleaned)

        self.api_keys: tuple[str, ...] = tuple(merged_keys)
        self.api_key: str = self.api_keys[0] if self.api_keys else ""
        self.default_model = default_model or "gemini-2.5-flash"
        self.lite_model = lite_model or "gemini-2.5-flash-lite"
        self.fallback_models: tuple[str, ...] = tuple(m for m in fallback_models if m)
        self._client_factory = client_factory
        self._clients: dict[str, genai.Client] = {}

    def _get_client(self, key: str) -> genai.Client:
        if key not in self._clients:
            if self._client_factory is not None:
                self._clients[key] = self._client_factory(key)
            else:
                self._clients[key] = genai.Client(api_key=key)
        return self._clients[key]

    def _ordered_keys(self) -> list[str]:
        global _RR_INDEX
        if not self.api_keys:
            raise RuntimeError(
                "Thiếu GEMINI_API_KEY / GEMINI_API_KEYS. Hãy cấu hình ít nhất một Gemini API key hợp lệ "
                "hoặc chạy với cờ --fetch-only để kiểm tra nguồn dữ liệu."
            )

        now = time.monotonic()
        ready: list[str] = []
        cooling: list[str] = []

        with _LOCK:
            expired = [k for k, (until, _) in _COOLDOWNS.items() if until <= now]
            for k in expired:
                _COOLDOWNS.pop(k, None)

            for k in self.api_keys:
                if k in _QUARANTINED:
                    continue
                if k in _COOLDOWNS:
                    cooling.append(k)
                else:
                    ready.append(k)

            pool = ready if ready else cooling
            if not pool:
                # All keys were previously quarantined; allow one final attempt pool if process restarted keys haven't changed
                pool = list(self.api_keys)

            start = _RR_INDEX % len(pool)
            _RR_INDEX += 1
            return pool[start:] + pool[:start]

    def _record_failure(self, key: str, err_str: str) -> str:
        kind = _classify_error(err_str)
        reason = _sanitize_error(err_str, self.api_keys)
        with _LOCK:
            if kind == "quarantine":
                _QUARANTINED[key] = reason
                _COOLDOWNS.pop(key, None)
            elif kind == "cooldown":
                _COOLDOWNS[key] = (time.monotonic() + _COOLDOWN_SECONDS, reason)
        return kind

    def _record_success(self, key: str) -> None:
        with _LOCK:
            _QUARANTINED.pop(key, None)
            _COOLDOWNS.pop(key, None)

    def _candidate_models(self, requested_model: str | None) -> list[str]:
        ordered: list[str] = []
        for m in [requested_model or self.default_model, *self.fallback_models, self.default_model]:
            if m and m not in ordered:
                ordered.append(m)
        return ordered

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
        model: str | None = None,
        temperature: float = 0.25,
        max_retries: int = 3,
    ) -> T:
        """Invoke Gemini API across healthy keys & fallback models and return a validated Pydantic model."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=temperature,
        )

        last_err = ""
        for target_model in self._candidate_models(model):
            keys_to_try = self._ordered_keys()
            attempts_limit = max(len(keys_to_try), min(max_retries, len(keys_to_try) + 1))

            for attempt_idx in range(attempts_limit):
                key = keys_to_try[attempt_idx % len(keys_to_try)]
                with _LOCK:
                    if attempt_idx >= len(keys_to_try) and key in _QUARANTINED:
                        continue
                try:
                    client = self._get_client(key)
                    response = client.models.generate_content(
                        model=target_model,
                        contents=user_prompt,
                        config=config,
                    )
                    parsed = getattr(response, "parsed", None)
                    if parsed is not None and isinstance(parsed, response_schema):
                        self._record_success(key)
                        return parsed
                    raw_text = _strip_json_fences(getattr(response, "text", "") or "")
                    if not raw_text:
                        raise ValueError("Empty text returned from Gemini API")
                    result = response_schema.model_validate_json(raw_text)
                    self._record_success(key)
                    return result
                except Exception as exc:
                    last_err = _sanitize_error(str(exc), self.api_keys)
                    kind = self._record_failure(key, str(exc))
                    masked = mask_key(key)
                    if kind == "model_not_found":
                        print(f"[model-fallback] {target_model} không khả dụng ({last_err}); chuyển model dự phòng...")
                        break
                    if kind == "quarantine":
                        print(f"[key-quarantined] {masked} trên {target_model}: {last_err}")
                        continue
                    if kind == "cooldown":
                        print(f"[key-cooldown] {masked} trên {target_model}: {last_err}")
                        continue
                    print(f"[retry {attempt_idx + 1}/{attempts_limit}] {target_model} ({masked}) failed: {last_err}")

        raise RuntimeError(f"Gemini generation failed across all models/keys: {last_err}")
