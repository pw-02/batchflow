from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from batchflow.common.models import StorageClass, now_ms


class LocalCacheStore:
    """
    Simple filesystem-backed cache/staging store.

    Layout:
      <root>/
        reusable/
          <cache_key>.bin
          <cache_key>.json
        transient/
          <delivery_id>.bin
          <delivery_id>.json

    Notes:
    - Reusable entries are intended for future reuse and generally do not expire.
    - Transient entries are short-lived delivery objects and usually have a TTL.
    - Metadata is stored in JSON sidecars for easy debugging and inspection.
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        worker_id: str,
        transient_default_ttl_seconds: int = 120,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.worker_id = worker_id
        self.transient_default_ttl_seconds = transient_default_ttl_seconds

        self.reusable_dir = self.root_dir / "reusable"
        self.transient_dir = self.root_dir / "transient"

        self.reusable_dir.mkdir(parents=True, exist_ok=True)
        self.transient_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()

    # -------------------------------------------------------------------------
    # Path helpers
    # -------------------------------------------------------------------------

    def _data_path(self, key: str, storage_class: StorageClass) -> Path:
        base = self.reusable_dir if storage_class == StorageClass.REUSABLE else self.transient_dir
        return base / f"{key}.bin"

    def _meta_path(self, key: str, storage_class: StorageClass) -> Path:
        base = self.reusable_dir if storage_class == StorageClass.REUSABLE else self.transient_dir
        return base / f"{key}.json"

    # -------------------------------------------------------------------------
    # Metadata helpers
    # -------------------------------------------------------------------------

    def _write_metadata(self, path: Path, payload: Dict[str, Any]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        tmp.replace(path)

    def _read_metadata(self, path: Path) -> Dict[str, Any]:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def get_metadata(self, key: str, storage_class: StorageClass) -> Optional[Dict[str, Any]]:
        meta_path = self._meta_path(key, storage_class)
        if not meta_path.exists():
            return None
        return self._read_metadata(meta_path)

    # -------------------------------------------------------------------------
    # Core storage operations
    # -------------------------------------------------------------------------

    def put_reusable(
        self,
        cache_key: str,
        payload: bytes,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Store a reusable cache entry and return its location.
        """
        with self._lock:
            data_path = self._data_path(cache_key, StorageClass.REUSABLE)
            meta_path = self._meta_path(cache_key, StorageClass.REUSABLE)
            self._atomic_write(data_path, payload)

            meta = {
                "key": cache_key,
                "storage_class": StorageClass.REUSABLE.value,
                "worker_id": self.worker_id,
                "location": str(data_path),
                "size_bytes": len(payload),
                "created_at_ms": now_ms(),
                "last_accessed_at_ms": now_ms(),
                "expires_at_ms": None,
                "metadata": metadata or {},
            }
            self._write_metadata(meta_path, meta)
            return str(data_path)

    def put_transient(
        self,
        delivery_id: str,
        payload: bytes,
        *,
        ttl_seconds: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Store a transient delivery object and return its location.
        """
        ttl_seconds = ttl_seconds if ttl_seconds is not None else self.transient_default_ttl_seconds
        expires_at_ms = now_ms() + int(ttl_seconds * 1000)

        with self._lock:
            data_path = self._data_path(delivery_id, StorageClass.TRANSIENT)
            meta_path = self._meta_path(delivery_id, StorageClass.TRANSIENT)
            self._atomic_write(data_path, payload)

            meta = {
                "key": delivery_id,
                "storage_class": StorageClass.TRANSIENT.value,
                "worker_id": self.worker_id,
                "location": str(data_path),
                "size_bytes": len(payload),
                "created_at_ms": now_ms(),
                "last_accessed_at_ms": now_ms(),
                "expires_at_ms": expires_at_ms,
                "metadata": metadata or {},
            }
            self._write_metadata(meta_path, meta)
            return str(data_path)

    def get_bytes(self, location: str | Path) -> bytes:
        """
        Retrieve payload bytes from a location path.
        """
        path = Path(location)
        if not path.exists():
            raise FileNotFoundError(f"cache location does not exist: {path}")

        data = path.read_bytes()

        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            try:
                meta = self._read_metadata(meta_path)
                meta["last_accessed_at_ms"] = now_ms()
                self._write_metadata(meta_path, meta)
            except Exception:
                # Metadata update failure should not block data reads.
                pass

        return data

    def exists(self, location: str | Path) -> bool:
        return Path(location).exists()

    def delete_transient(self, delivery_id: str) -> None:
        """
        Delete a transient delivery object if present.
        """
        with self._lock:
            data_path = self._data_path(delivery_id, StorageClass.TRANSIENT)
            meta_path = self._meta_path(delivery_id, StorageClass.TRANSIENT)
            data_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)

    def evict_reusable(self, cache_key: str) -> None:
        """
        Remove a reusable cache entry.
        """
        with self._lock:
            data_path = self._data_path(cache_key, StorageClass.REUSABLE)
            meta_path = self._meta_path(cache_key, StorageClass.REUSABLE)
            data_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)

    # -------------------------------------------------------------------------
    # Cleanup / maintenance
    # -------------------------------------------------------------------------

    def cleanup_expired_transient(self) -> int:
        """
        Remove expired transient entries. Returns number of deleted entries.
        """
        deleted = 0
        now = now_ms()

        with self._lock:
            for meta_path in self.transient_dir.glob("*.json"):
                try:
                    meta = self._read_metadata(meta_path)
                except Exception:
                    continue

                expires_at_ms = meta.get("expires_at_ms")
                key = meta.get("key")
                if key is None:
                    continue

                if expires_at_ms is not None and now >= int(expires_at_ms):
                    data_path = self._data_path(key, StorageClass.TRANSIENT)
                    data_path.unlink(missing_ok=True)
                    meta_path.unlink(missing_ok=True)
                    deleted += 1

        return deleted

    def transient_usage_bytes(self) -> int:
        return self._dir_usage(self.transient_dir)

    def reusable_usage_bytes(self) -> int:
        return self._dir_usage(self.reusable_dir)

    def total_usage_bytes(self) -> int:
        return self.transient_usage_bytes() + self.reusable_usage_bytes()

    def clear_all(self) -> None:
        with self._lock:
            shutil.rmtree(self.root_dir, ignore_errors=True)
            self.reusable_dir.mkdir(parents=True, exist_ok=True)
            self.transient_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _atomic_write(self, path: Path, payload: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)

    def _dir_usage(self, path: Path) -> int:
        total = 0
        for child in path.glob("*.bin"):
            try:
                total += child.stat().st_size
            except FileNotFoundError:
                pass
        return total