"""Persistence factory and shared deterministic ID helper."""

from __future__ import annotations

import hashlib
from typing import Union

from .config import Settings
from .sqlite_store import SQLiteStore


def deterministic_id(key: str) -> str:
    """Compute stable 24-char document ID from a canonical key/URL."""
    return hashlib.sha256(key.strip().encode("utf-8")).hexdigest()[:24]


def get_store(settings: Settings) -> Union[SQLiteStore, "FirestoreStore"]:  # type: ignore[name-defined]
    """Return configured persistence store (SQLite self-hosted or Cloud Firestore)."""
    if settings.storage_backend == "sqlite":
        return SQLiteStore(settings.sqlite_db_path)
    from .firestore_store import FirestoreStore

    return FirestoreStore(settings)
