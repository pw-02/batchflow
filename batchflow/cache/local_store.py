from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from batchflow.common.models import StorageClass


TransientStorageBackend = Literal["disk", "memory"]


@dataclass
class CacheRecord:
    key: str
    storage_class: StorageClass
    location: str
    size_bytes: int
    created_at_ms: int
    expires_at_ms: int
    metadata: dict[str, str]


def _now_ms() -> int:
    return int(time.time() * 1000)


class LocalCacheStore:
    """
    Local worker cache store.

    Reusable batches:
    - always stored on local disk
    - keyed by cache_key

    Transient batches:
    - optionally stored either on local disk or in memory
    - keyed by batch_id

    This keeps coordinator / worker interfaces stable while allowing fast transient
    fetches for benchmarking.
    """

    def __init__(
        self,
        *,
        root_dir: str | Path,
        worker_id: str,
        transient_storage_backend: TransientStorageBackend = "disk",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.worker_id = worker_id
        self.transient_storage_backend = transient_storage_backend

        self.worker_root = self.root_dir / worker_id
        self.reusable_root = self.worker_root / "reusable"
        self.transient_root = self.worker_root / "transient"

        self.reusable_root.mkdir(parents=True, exist_ok=True)
        self.transient_root.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()

        self._reusable_meta: dict[str, CacheRecord] = {}
        self._transient_meta: dict[str, CacheRecord] = {}

        # Only used when transient backend == "memory"
        self._transient_payloads: dict[str, bytes] = {}

    # ------------------------------------------------------------------
    # public API expected by worker runtime
    # ------------------------------------------------------------------

    def put_reusable(
        self,
        key: str,
        payload: bytes,
        *,
        metadata: Optional[dict[str, object]] = None,
    ) -> None:
        with self._lock:
            path = self._reusable_file_path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)

            record = CacheRecord(
                key=key,
                storage_class=StorageClass.REUSABLE,
                location=str(path),
                size_bytes=len(payload),
                created_at_ms=_now_ms(),
                expires_at_ms=0,
                metadata=self._stringify_metadata(metadata),
            )
            self._reusable_meta[key] = record

    def put_transient(
        self,
        key: str,
        payload: bytes,
        *,
        ttl_seconds: int,
        metadata: Optional[dict[str, object]] = None,
    ) -> None:
        expires_at_ms = _now_ms() + max(0, int(ttl_seconds)) * 1000

        with self._lock:
            if self.transient_storage_backend == "memory":
                location = self._memory_location(key)
                self._transient_payloads[location] = payload
            elif self.transient_storage_backend == "disk":
                path = self._transient_file_path(key)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                location = str(path)
            else:
                raise ValueError(
                    f"unknown transient_storage_backend={self.transient_storage_backend}"
                )

            record = CacheRecord(
                key=key,
                storage_class=StorageClass.TRANSIENT,
                location=location,
                size_bytes=len(payload),
                created_at_ms=_now_ms(),
                expires_at_ms=expires_at_ms,
                metadata=self._stringify_metadata(metadata),
            )
            self._transient_meta[key] = record

    def get_metadata(
        self,
        key: str,
        storage_class: StorageClass,
    ) -> Optional[dict[str, str]]:
        with self._lock:
            if storage_class == StorageClass.REUSABLE:
                record = self._reusable_meta.get(key)
            elif storage_class == StorageClass.TRANSIENT:
                record = self._transient_meta.get(key)
            else:
                raise ValueError(f"unsupported storage_class={storage_class}")

            if record is None:
                return None

            if (
                storage_class == StorageClass.TRANSIENT
                and record.expires_at_ms > 0
                and record.expires_at_ms <= _now_ms()
            ):
                self._delete_transient_record(key, record)
                return None

            return {
                "key": record.key,
                "location": record.location,
                "size_bytes": str(record.size_bytes),
                "created_at_ms": str(record.created_at_ms),
                "expires_at_ms": str(record.expires_at_ms),
                **record.metadata,
            }

    def get_bytes(self, location: str) -> bytes:
        with self._lock:
            if self._is_memory_location(location):
                payload = self._transient_payloads.get(location)
                if payload is None:
                    raise FileNotFoundError(f"memory payload not found: {location}")
                return payload

        # disk path
        path = Path(location)
        if not path.exists():
            raise FileNotFoundError(f"payload not found: {location}")
        return path.read_bytes()

    def cleanup_expired_transient(self) -> None:
        with self._lock:
            expired_keys: list[str] = []

            now_ms = _now_ms()
            for key, record in self._transient_meta.items():
                if record.expires_at_ms > 0 and record.expires_at_ms <= now_ms:
                    expired_keys.append(key)

            for key in expired_keys:
                record = self._transient_meta.get(key)
                if record is not None:
                    self._delete_transient_record(key, record)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _delete_transient_record(self, key: str, record: CacheRecord) -> None:
        if self._is_memory_location(record.location):
            self._transient_payloads.pop(record.location, None)
        else:
            try:
                Path(record.location).unlink(missing_ok=True)
            except Exception:
                pass

        self._transient_meta.pop(key, None)

    def _reusable_file_path(self, key: str) -> Path:
        safe = self._safe_name(key)
        return self.reusable_root / f"{safe}.bin"

    def _transient_file_path(self, key: str) -> Path:
        safe = self._safe_name(key)
        return self.transient_root / f"{safe}.bin"

    def _memory_location(self, key: str) -> str:
        safe = self._safe_name(key)
        return f"memory://transient/{self.worker_id}/{safe}"

    def _is_memory_location(self, location: str) -> bool:
        return location.startswith("memory://")

    def _safe_name(self, value: str) -> str:
        return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value)

    def _stringify_metadata(
        self,
        metadata: Optional[dict[str, object]],
    ) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v in (metadata or {}).items():
            out[str(k)] = str(v)
        return out

    # ------------------------------------------------------------------
    # optional utility
    # ------------------------------------------------------------------

    def clear_all(self) -> None:
        with self._lock:
            self._reusable_meta.clear()
            self._transient_meta.clear()
            self._transient_payloads.clear()

        try:
            shutil.rmtree(self.worker_root, ignore_errors=True)
        except Exception:
            pass

        self.reusable_root.mkdir(parents=True, exist_ok=True)
        self.transient_root.mkdir(parents=True, exist_ok=True)