from __future__ import annotations

import functools
import math
import os
import time
import logging
from io import BytesIO
from dataclasses import dataclass
from typing import List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torchvision.transforms as T
import redis
import lz4.frame

from batchflow.client.s3_loader_factory import ImageFolderS3Loader

logger = logging.getLogger(__name__)
# from disdl.s3_loader_factory import BaseS3Loader  # your factory class

logger = logging.getLogger(__name__)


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
    

    
class CoorDLDataset(torch.utils.data.Dataset):
    def __init__(self, 
            job_id: int,
            dataset_name: str,
            dataset_dir: str,
            total_jobs: int,
            transform=None,
            cache_host: str = "localhost",
            cache_port: int = 6379,
            ssl: bool = False,
            use_compression: bool = True,
            synchronized_mode: bool = True,):
        
        self.job_id = job_id
        self.dataset_name = dataset_name
        self.dataset_dir = dataset_dir
        self.total_jobs = total_jobs

        self.transform = transform or T.ToTensor()

        # Cache settings
        self.use_cache = bool(cache_host and cache_port)
        self.cache_host = cache_host
        self.cache_port = cache_port
        self.ssl = ssl
        self.use_compression = use_compression
        self.synchronized_mode = synchronized_mode

        self.redis_client: Optional[redis.StrictRedis] = None
        self.executor = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)


        # Discover samples and delay loader construction until first use
        s3_loader = self._init_s3_loader()
        self.samples = s3_loader.load_sample_list()  # dict[class_name] -> list[blob_key]
        self.s3_loader: Optional[ImageFolderS3Loader] = None
      
    # --- pickling support for worker processes ---
    def __getstate__(self):
        state = self.__dict__.copy()
        # Redis client is not picklable; drop it
        state["redis_client"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Recreate client lazily on demand

    # --- helpers ---
    def _init_s3_loader(self) -> ImageFolderS3Loader:
        name = self.dataset_name.lower()
        if "imagenet" in name or "cifar" in name:
            return ImageFolderS3Loader(dataset_location=self.dataset_dir)
        raise ValueError(f"Unknown dataset type: {self.dataset_name}")

    def _ensure_cache(self) -> None:
        """Initialize Redis cache client if not already connected."""
        if self.use_cache and self.redis_client is None:
            self.redis_client = redis.StrictRedis(
                host=self.cache_host, port=self.cache_port, ssl=self.ssl
            )
    
    
    
    def get_cached_batch(
        self, batch_key: str, max_retries: int = 0, retry_interval: float = 0.5
    ) -> Tuple[float, Optional[bytes]]:
        """
        Try to get batch from cache, retrying if not found.
        Returns (waiting_time, data) where waiting_time is how long we spent
        waiting *after the first miss* until the batch was found.
        """

        if not getattr(self, "use_cache", True):
            return 0.0, None

        # --- First attempt ---
        try:
            self._ensure_cache()
            cached = self.redis_client.get(batch_key)
            if cached:
                return 0.0, cached  # immediate hit, no waiting
        except Exception as e:
            logging.warning(f"[Attempt 0] Failed to get {batch_key}: {e}")

        # --- Miss: now start waiting timer ---
        start_wait = time.perf_counter()
        for attempt in range(1, max_retries + 1):
            try:
                cached = self.redis_client.get(batch_key)
                if cached:
                    waited = time.perf_counter() - start_wait
                    return waited, cached
            except Exception as e:
                logging.warning(f"[Attempt {attempt}] Failed to get {batch_key}: {e}")

            if attempt < max_retries:
                time.sleep(retry_interval)

        waited = time.perf_counter() - start_wait
        return waited, None

    
    # def get_cached_batch_until(
    #     self,
    #     batch_key: str,
    #     *,
    #     timeout_s: Optional[float] = None,
    #     poll_interval: float = 0.25,
    # ) -> Optional[bytes]:
    #     """Wait until a batch appears in cache, up to timeout_s. None => wait forever."""
    #     if not self.use_cache:
    #         return None
    #     self._ensure_cache()
    #     deadline = None if timeout_s is None else (time.perf_counter() + timeout_s)
    #     while True:
    #         try:
    #             cached = self.redis_client.get(batch_key)  # type: ignore[union-attr]
    #             if cached:
    #                 return cached
    #         except Exception as e:
    #             logger.debug(f"Redis GET '{batch_key}' failed while waiting: {e}")
    #         if deadline is not None and time.perf_counter() >= deadline:
    #             return None
    #         time.sleep(poll_interval)
    
    def set_cached_batch_if_absent(
        self, batch_id: str, minibatch: bytes, max_retries: int = 0, retry_interval: float = 0.1
    ) -> bool:
        if not self.use_cache:
            return False
        self._ensure_cache()
        retries = 0
        while retries <= max_retries:
            try:
                # NX means "only set if key does not already exist"
                ok = self.redis_client.set(batch_id, minibatch, nx=True)  # type: ignore
                if ok:
                    self._init_remain_counter_if_absent(batch_id)
                return bool(ok)
            except Exception as e:
                logger.debug(f"[RETRY {retries}] Failed to cache batch '{batch_id}': {e}")
                retries += 1
                if retries <= max_retries:
                    time.sleep(retry_interval)
        logger.warning(f"Failed to cache batch '{batch_id}' after {max_retries} retries")
        return False
    

    def _remain_key(self, batch_id: str) -> str:
        return f"batch:{batch_id}:remain"

    def _init_remain_counter_if_absent(self, batch_id: str) -> None:
        """Owner initializes remaining-consumers counter after caching the payload."""
        if not self.use_cache:
            return
        self._ensure_cache()
        try:
            # Set (or reset) remain counter to total_jobs with a TTL for hygiene
            self.redis_client.set(self._remain_key(batch_id), int(self.total_jobs), nx=True)

        except Exception as e:
            logger.debug(f"Failed to init remain counter for '{batch_id}': {e}")

    def _decrement_and_maybe_evict(self, batch_id: str) -> None:
        """Every consumer calls this after obtaining a batch.
        When remaining hits 0, evict payload + counter (non-blocking)."""
        if not self.use_cache:
            return
        self._ensure_cache()
        try:
            remaining = self.redis_client.decr(self._remain_key(batch_id))  # type: ignore[union-attr]
            if remaining <= 0:
                # Evict both keys atomically; prefer UNLINK to avoid blocking Redis on large payloads
                pipe = self.redis_client.pipeline()
                pipe.unlink(batch_id)
                pipe.unlink(self._remain_key(batch_id))
                pipe.execute()
        except Exception as e:
            logger.debug(f"Remain counter update failed for '{batch_id}': {e}")

    
      # --- (de)serialization ---
    def decompress(self, data: bytes) -> bytes:
        return lz4.frame.decompress(data) if self.use_compression else data

    def compress(self, data: bytes) -> bytes:
        return lz4.frame.compress(data) if self.use_compression else data

    def deserialize(self, data: bytes) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self.decompress(data)
        with BytesIO(data) as buffer:
            return torch.load(buffer)

    def serialize(self, inputs: torch.Tensor, labels: torch.Tensor) -> bytes:
        with BytesIO() as buffer:
            torch.save((inputs, labels), buffer)
            return self.compress(buffer.getvalue())

    # --- transforms & indexing ---
    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label

    def __len__(self) -> int:
        return sum(len(v) for v in self.samples.values())
    
    @functools.cached_property
    def _classed_items(self) -> List[Tuple[str, int]]:
        """Deterministic mapping (blob_key, class_idx)."""
        classes = sorted(self.samples.keys())
        return [
            (blob, class_index)
            for class_index, cls in enumerate(classes)
            for blob in self.samples[cls]
        ]

    def __del__(self):
        # clean up pool explicitly
        if hasattr(self, "executor") and self.executor:
            self.executor.shutdown(wait=True)

    def __getitem__(self, batch_metadata):
        if self.s3_loader is None:
            self.s3_loader = self._init_s3_loader()
        
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else None

        iter_start = time.perf_counter()
        fetch_time = 0.0
        transform_time = 0.0
        cache_polling_time = 0.0
        batch_inputs = batch_labels = None
        batch_id, batch_indices, is_batch_owner = batch_metadata
        cache_hit = False
        # Try fetching batch from cache (quick attempt)
        fetch_start = time.perf_counter()
        wait_time, cached_batch = self.get_cached_batch(batch_id, max_retries=0)
        fetch_time += time.perf_counter() - fetch_start

        if cached_batch:
            cache_hit = True
            t0 = time.perf_counter()
            batch_inputs, batch_labels = self.deserialize(cached_batch)
            transform_time += time.perf_counter() - t0

        elif not is_batch_owner and not self.synchronized_mode:
            fetch_start = time.perf_counter()
            # Non-owner waits for peer to cache
            cache_polling_time, cached_batch = self.get_cached_batch(batch_id, max_retries=600, retry_interval=0.1)
            fetch_time += time.perf_counter() - fetch_start
            cache_polling_time = cache_polling_time
            
            if cached_batch is not None:
                cache_hit = True
                t0 = time.perf_counter()
                batch_inputs, batch_labels = self.deserialize(cached_batch)
                transform_time += time.perf_counter() - t0
        
        if (not cached_batch) and (is_batch_owner or not self.synchronized_mode):
            # Owner (or unsynchronized mode) loads & transforms from S3
            fetch_start = time.perf_counter()
            sample_list = [self._classed_items[idx] for idx in batch_indices]
            batch_samples = self.s3_loader.load_samples(sample_list)
            fetch_time += time.perf_counter() - fetch_start

            t0 = time.perf_counter()
            results = list(self.executor.map(self.apply_transform, batch_samples))
            batch_inputs, batch_labels = zip(*results)
            batch_inputs = torch.stack(batch_inputs)
            batch_labels = torch.tensor(batch_labels, dtype=torch.long)
            transform_time += time.perf_counter() - t0

            # Cache if owner
            if self.use_cache:
                cache_start = time.perf_counter()
                serialized_batch = self.serialize(batch_inputs, batch_labels)
                self.set_cached_batch_if_absent(batch_id, serialized_batch, max_retries=2)
                transform_time += time.perf_counter() - cache_start

        self._decrement_and_maybe_evict(batch_id)

        total_time = time.perf_counter() - iter_start
        return (batch_inputs, batch_labels), DataloadMetrics(
            batch_id=batch_id,
            fetch_time=fetch_time,
            transform_time=transform_time,
            cache_hit=cache_hit,
            grpc_overhead=0.0,
            total_time=total_time,
            worker_id=worker_id,
            cache_length=int(self.redis_client.dbsize()/2) if self.use_cache else 0,
            cache_polling_time=cache_polling_time
        )