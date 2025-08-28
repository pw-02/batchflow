import time
import os
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Dict, Any, Iterator, Tuple

import torch
import torchvision.transforms as T
from torch.utils.data import IterableDataset, get_worker_info

from batchflow.client.fetcher_base import BatchFetcherBase
import logging
logger = logging.getLogger(__name__)

@dataclass
class DataloadMetrics:
    """Timing and cache statistics for a fetched batch."""
    batch_id: str
    fetch_time: float
    transform_time: float
    cache_hit: bool
    batch_is_cached: bool
    grpc_overhead: float
    total_time: float
    worker_id: Optional[int] = None
    cache_length: Optional[int] = None


class BatchFetcherTorch(BatchFetcherBase):
    """Fetcher that retrieves, transforms, and caches batches for PyTorch training."""

    def __init__(self, *args, transform: Optional[Dict[str, Any]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.transform = (
            self.build_transforms_from_dict(transform) if transform else (lambda x: x)
        )

    def deserialize(self, data: bytes) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decompress and load a batch from bytes."""
        data = self.decompress(data)
        with BytesIO(data) as buffer:
            return torch.load(buffer)

    def serialize(self, inputs: torch.Tensor, labels: torch.Tensor) -> bytes:
        """Serialize and compress a batch for cache storage."""
        with BytesIO() as buffer:
            torch.save((inputs, labels), buffer)
            return self.compress(buffer.getvalue())

    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label

    def build_transforms_from_dict(self, config: Dict[str, Any]) -> T.Compose:
        transforms_list = []
        # resize
        if "resize" in config:
            size = config["resize"]
            transforms_list.append(T.Resize(size))

        # # crop
        # if "crop" in config:
        #     size = config["crop"]
        #     transforms_list.append(T.CenterCrop(size))

        # augmentations
        for aug in config.get("augmentations", []):
            if isinstance(aug, str):  # e.g. "RandomHorizontalFlip"
                aug_name, aug_args = aug, {}
            elif isinstance(aug, dict):  # e.g. {"ColorJitter": {...}}
                aug_name, aug_args = next(iter(aug.items()))
            else:
                raise ValueError(f"Unsupported augmentation format: {aug}")

            if not hasattr(T, aug_name):
                raise ValueError(f"Unsupported augmentation: {aug_name}")
            transform_cls = getattr(T, aug_name)
            transforms_list.append(transform_cls(**aug_args))

        # always ToTensor before Normalize
        transforms_list.append(T.ToTensor())

        # normalize
        if "normalize" in config:
            norm = config["normalize"]
            transforms_list.append(T.Normalize(mean=norm["mean"], std=norm["std"]))

        return T.Compose(transforms_list)

    def fetch_batch(self) -> Dict[str, Any]:
        """Fetch one batch (from cache or S3), apply transforms, and update cache if needed."""
        iter_start = time.perf_counter()

        # Metadata request
        next_batch_response = self.request_next_batch_metadata()
        batch_id = next_batch_response["batch_id"]
        sample_list = next_batch_response["samples"]
        cache_on_miss = next_batch_response["cache_on_miss"]
        caache_status = next_batch_response.get("cache_status", "NOT_CACHED")
        grpc_overhead = time.perf_counter() - iter_start

        cache_hit = False
        fetch_time = transform_time = 0.0
        batch_is_cached = False

        # Try cache first
        cached_batch = None
        # logger.info(f"Cache status for batch '{batch_id}': {caache_status}")
        # print(f"Cache status for batch '{batch_id}': {caache_status}")
        if self.use_cache and caache_status != "NOT_CACHED":
        # if self.use_cache:
            fetch_start = time.perf_counter()
            # cached_batch = self.get_cached_batch(batch_id, max_retries=200, retry_interval=0.1)
            cached_batch = self.get_cached_batch(batch_id, max_retries=200, retry_interval=0.1)
            fetch_time = time.perf_counter() - fetch_start

        if cached_batch:
            cache_hit = True
            transform_start = time.perf_counter()
            batch_inputs, batch_labels = self.deserialize(cached_batch)
            transform_time = time.perf_counter() - transform_start
            batch_is_cached = True
        else:
            # Load from S3
            fetch_start = time.perf_counter()
            batch_samples = self.s3_loader.load_samples(sample_list)
            fetch_time = time.perf_counter() - fetch_start

            # Apply transforms in parallel
            transform_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
                results = list(executor.map(self.apply_transform, batch_samples))
            batch_inputs, batch_labels = zip(*results)
            batch_inputs = torch.stack(batch_inputs)
            batch_labels = torch.tensor(batch_labels, dtype=torch.long)
            transform_time = time.perf_counter() - transform_start

            # Cache the batch if configured
            if cache_on_miss and self.use_cache:
                cache_start = time.perf_counter()
                serialized_batch = self.serialize(batch_inputs, batch_labels)
                batch_is_cached = self.set_cached_batch(batch_id, serialized_batch)
                # optional: record cache_time separately
                transform_time += time.perf_counter() - cache_start

        # Notify consumption
        self.notify_batch_consumed(batch_id, batch_is_cached)

        return {
            "batch_id": batch_id,
            "inputs": batch_inputs,
            "labels": batch_labels,
            "cache_hit": cache_hit,
            "grpc_overhead": grpc_overhead,
            "fetch_time": fetch_time,
            "transform_time": transform_time,
            "batch_is_cached": batch_is_cached,
            "total_time": time.perf_counter() - iter_start,
        }


class BatchFlowTorchDataset(IterableDataset):
    """PyTorch IterableDataset wrapping BatchFetcherTorch."""

    def __init__(
        self,
        job_id: str,
        dataset_path: str,
        grpc_host: str,
        grpc_port: int,
        cache_host: str,
        cache_port: int,
        transform_dict: Optional[Dict[str, Any]],
        batches_per_epoch: int,
    ):
        self.transform_dict = transform_dict
        self.batches_per_epoch = batches_per_epoch
        self.fetcher_args = {
            "job_id": job_id,
            "dataset_path": dataset_path,
            "grpc_host": grpc_host,
            "grpc_port": grpc_port,
            "cache_host": cache_host,
            "cache_port": cache_port,
        }

    def __iter__(self) -> Iterator[Tuple[Tuple[torch.Tensor, torch.Tensor], DataloadMetrics]]:
        worker_info = get_worker_info()
        fetcher = BatchFetcherTorch(**self.fetcher_args, transform=self.transform_dict)
        
        if worker_info is None:
            start, end = 0, self.batches_per_epoch
        else:
            per_worker = self.batches_per_epoch // worker_info.num_workers
            start = worker_info.id * per_worker
            end = (start + per_worker if worker_info.id != worker_info.num_workers - 1
                   else self.batches_per_epoch)

        for _ in range(start, end):
            batch = fetcher.fetch_batch()
            inputs, labels = batch["inputs"], batch["labels"]
            metrics = DataloadMetrics(
                batch_id=batch["batch_id"],
                fetch_time=batch["fetch_time"],
                transform_time=batch["transform_time"],
                cache_hit=batch["cache_hit"],
                grpc_overhead=batch["grpc_overhead"],
                total_time=batch["total_time"],
                batch_is_cached=batch["batch_is_cached"],
                worker_id=worker_info.id if worker_info else None,
                cache_length=fetcher.get_cache_size(),
            )
            yield (inputs, labels), metrics

    def __len__(self) -> int:
        return self.batches_per_epoch
