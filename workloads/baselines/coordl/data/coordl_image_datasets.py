import functools
import os
import time
import logging
from typing import List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import torch
import torchvision.transforms as T
import redis
from batchflow.client.s3_loader_factory import ImageFolderS3Loader
from workloads.baselines.coordl.data.common import (
    DataloadMetrics,
    deserialize, 
    get_cached_batch,
    serialize,
    set_cached_batch_if_absent,
    decrement_and_maybe_evict,
)


class BaseCoorDLDataset(torch.utils.data.Dataset):
    """Base dataset with shared logic for CoorDL S3-backed datasets."""

    def __init__(self, dataset_dir: str, total_jobs: int,
                 transform=None, cache_host: str = "localhost", cache_port: int = 6379,
                 use_compression: bool = True, synchronized_mode: bool = True,
                 logger: Optional[logging.Logger] = None):
        self.dataset_dir = dataset_dir
        self.total_jobs = total_jobs
        self.transform = transform or T.ToTensor()
        self.use_cache = bool(cache_host and cache_port)
        self.cache_host = cache_host
        self.cache_port = cache_port
        self.use_compression = use_compression
        self.synchronized_mode = synchronized_mode
        self.redis_client: Optional[redis.StrictRedis] = None
        self.executor = None
        self.logger = logger or logging.getLogger(__name__)

        s3_loader = self._init_s3_loader()
        self.samples = self._load_samples(s3_loader)   # defer to subclass
        self.s3_loader: Optional[ImageFolderS3Loader] = None

    # ---------------- Base utilities ----------------
    def __getstate__(self):
        state = self.__dict__.copy()
        state["redis_client"] = None
        return state
    
    def __setstate__(self, state):
        self.__dict__.update(state)
    
    def __del__(self):
        if hasattr(self, "executor") and self.executor:
            self.executor.shutdown(wait=True)

    def _init_s3_loader(self) -> ImageFolderS3Loader:
        return ImageFolderS3Loader(dataset_location=self.dataset_dir,
                                   use_local_folder=False,
                                   num_workers=4,
                                   logger=self.logger)

    def _ensure_cache(self) -> None:
        if self.use_cache and self.redis_client is None:
            self.redis_client = redis.StrictRedis(host=self.cache_host, port=self.cache_port)

    @functools.cached_property
    def _classed_items(self) -> List[Tuple[str, int]]:
        """Deterministic mapping (blob_key, class_idx)."""
        classes = sorted(self.samples.keys())
        return [(blob, class_index) for class_index, cls in enumerate(classes) for blob in self.samples[cls]]

    # ---------------- Dataset protocol ----------------
    def __len__(self) -> int:
        return sum(len(v) for v in self.samples.values())

    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label

    def __getitem__(self, batch_metadata):
        if self.s3_loader is None:
            self.s3_loader = self._init_s3_loader()
        if self.redis_client is None and self.use_cache:
            self._ensure_cache()
        
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else None
        
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
        
        iter_start = time.perf_counter()
        fetch_time = transform_time = cache_polling_time = 0.0
        batch_inputs = batch_labels = None
        batch_id, batch_indices, is_batch_owner = batch_metadata
        cache_hit = False

        # --- Try cache ---
        fetch_start = time.perf_counter()
        wait_time, cached_batch = get_cached_batch(
            self.redis_client, batch_id, max_retries=0,
            retry_interval=0.1, logger=self.logger) if self.use_cache else (0.0, None)
        fetch_time += time.perf_counter() - fetch_start

        if cached_batch:
            cache_hit = True
            t0 = time.perf_counter()
            batch_inputs, batch_labels = deserialize(cached_batch, self.use_compression)
            transform_time += time.perf_counter() - t0

        elif not is_batch_owner and self.synchronized_mode:
            fetch_start = time.perf_counter()
            cache_polling_time, cached_batch = get_cached_batch(
                self.redis_client, batch_id,
                max_retries=600, retry_interval=0.1, logger=self.logger) if self.use_cache else (0.0, None)
            fetch_time += time.perf_counter() - fetch_start

            if cached_batch is not None:
                cache_hit = True
                t0 = time.perf_counter()
                batch_inputs, batch_labels = deserialize(cached_batch, self.use_compression)
                transform_time += time.perf_counter() - t0

        if not cached_batch:
            # --- Owner loads & transforms ---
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

            if self.use_cache:
                cache_start = time.perf_counter()
                serialized_batch = serialize((batch_inputs, batch_labels), self.use_compression)
                set_cached_batch_if_absent(self.redis_client, batch_id, serialized_batch,
                                           max_retries=2, retry_interval=0.1, logger=self.logger)
                transform_time += time.perf_counter() - cache_start

        if self.use_cache:
            decrement_and_maybe_evict(self.redis_client, batch_id, self.total_jobs, self.logger)

        if batch_inputs is None or batch_labels is None:
            raise RuntimeError("Failed to load batch data")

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

    # ---------------- Abstract hook ----------------
    def _load_samples(self, s3_loader: ImageFolderS3Loader):
        """Implemented in subclass."""
        raise NotImplementedError


# ---------------- Specializations ----------------
class CoorDLImageNetDataset(BaseCoorDLDataset):
    def _load_samples(self, s3_loader: ImageFolderS3Loader):
        return s3_loader.load_sample_list()   # dict[class_name] -> list[blob_key]


class CoorDLOpenImagesDataset(BaseCoorDLDataset):
    def _load_samples(self, s3_loader: ImageFolderS3Loader):
        return s3_loader.load_openimages_sample_list()  # dict[class_idx or label] -> list[blob_key]
