
import logging
import time
from typing import Optional, Tuple
from dataclasses import dataclass
import redis
import torch
import lz4.frame
from io import BytesIO



@dataclass
class DataloadMetrics:
    batch_id: str
    fetch_time: float
    transform_time: float
    cache_hit: bool
    grpc_overhead: float
    total_time: float
    worker_id: Optional[int] = None
    cache_length: Optional[int] = None
    cache_polling_time: float = 0.0  # Time spent polling the cache


def get_cached_batch(
                redis_client: redis.StrictRedis, 
                batch_key: str, 
                max_retries: int = 0, 
                retry_interval: float = 0.5,
                logger: logging.Logger = logging.getLogger(__name__)) -> Tuple[float, Optional[bytes]]:
        # --- First attempt ---
        try:
            cached = redis_client.get(batch_key)
            if cached:
                return 0.0, cached  # immediate hit, no waiting
        except Exception as e:
            logger.warning(f"[Attempt 0] Failed to get {batch_key}: {e}")

        # --- Miss: now start waiting timer ---
        start_wait = time.perf_counter()
        for attempt in range(1, max_retries + 1):
            try:
                cached = redis_client.get(batch_key)
                if cached:
                    waited = time.perf_counter() - start_wait
                    return waited, cached
            except Exception as e:
                logger.warning(f"[Attempt {attempt}] Failed to get {batch_key}: {e}")

            if attempt < max_retries:
                time.sleep(retry_interval)

        waited = time.perf_counter() - start_wait
        return waited, None

def set_cached_batch_if_absent(
          redis_client: redis.StrictRedis, 
          batch_id: str, 
          minibatch: bytes, 
          max_retries: int = 0, 
          retry_interval: float = 0.1,
          logger: logging.Logger = logging.getLogger(__name__)
    ) -> bool:
        
        retries = 0
        while retries <= max_retries:
            try:
                # NX means "only set if key does not already exist"
                ok = redis_client.set(batch_id, minibatch, nx=True)  # type: ignore
                if ok:
                    # self._init_remain_counter_if_absent(batch_id)
                    pass
                return bool(ok)
            except Exception as e:
                logger.debug(f"[RETRY {retries}] Failed to cache batch '{batch_id}': {e}")
                retries += 1
                if retries <= max_retries:
                    time.sleep(retry_interval)
        logger.warning(f"Failed to cache batch '{batch_id}' after {max_retries} retries")
        return False
    

def _remain_key(batch_id: str) -> str:
    return f"batch:{batch_id}:remain"

def decrement_and_maybe_evict(redis_client: redis.StrictRedis, batch_id: str, total_jobs: int, logger: logging.Logger) -> None:
        try:
            redis_client.set(_remain_key(batch_id), int(total_jobs), nx=True)
            remaining = redis_client.decr(_remain_key(batch_id))  # type: ignore[union-attr]
            if remaining <= 0:
                # Evict both keys atomically; prefer UNLINK to avoid blocking Redis on large payloads
                pipe = redis_client.pipeline()
                pipe.unlink(batch_id)
                pipe.unlink(_remain_key(batch_id))
                pipe.execute()
        except Exception as e:
            logger.debug(f"Remain counter update failed for '{batch_id}': {e}")

# --- (de)serialization ---
def decompress(data: bytes, use_compression: bool) -> bytes:
    return lz4.frame.decompress(data) if use_compression else data

def compress(data: bytes, use_compression: bool) -> bytes:
    return lz4.frame.compress(data) if use_compression else data

def deserialize(data: bytes, use_compression: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    data = decompress(data, use_compression)
    with BytesIO(data) as buffer:
        return torch.load(buffer)

def serialize(inputs: torch.Tensor, labels: torch.Tensor, use_compression: bool) -> bytes:
    with BytesIO() as buffer:
        torch.save((inputs, labels), buffer)
        return compress(buffer.getvalue(), use_compression)