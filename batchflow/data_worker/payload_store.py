from __future__ import annotations

import threading
from dataclasses import dataclass

from batchflow.common.core import now_ms


@dataclass
class StoredPayload:
    payload: bytes
    expires_at_ms: int = 0


class InMemoryPayloadStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._payloads: dict[tuple[int, str], StoredPayload] = {}

    def put(
        self,
        *,
        key: str,
        storage_class: int,
        payload: bytes,
        ttl_seconds: float | None = None,
    ) -> int:
        expires_at_ms = 0

        if ttl_seconds is not None and ttl_seconds > 0:
            expires_at_ms = now_ms() + int(ttl_seconds * 1000)

        with self._lock:
            self._payloads[(storage_class, key)] = StoredPayload(
                payload=payload,
                expires_at_ms=expires_at_ms,
            )

        return expires_at_ms

    def get(
        self,
        *,
        key: str,
        storage_class: int,
    ) -> bytes | None:
        current_time_ms = now_ms()
        store_key = (storage_class, key)

        with self._lock:
            item = self._payloads.get(store_key)

            if item is None:
                return None

            if item.expires_at_ms and item.expires_at_ms <= current_time_ms:
                del self._payloads[store_key]
                return None

            return item.payload

    def cleanup_expired(self) -> None:
        current_time_ms = now_ms()

        with self._lock:
            expired_keys = [
                key
                for key, item in self._payloads.items()
                if item.expires_at_ms and item.expires_at_ms <= current_time_ms
            ]

            for key in expired_keys:
                del self._payloads[key]