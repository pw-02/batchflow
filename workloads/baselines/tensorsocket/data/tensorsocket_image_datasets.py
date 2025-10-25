from dataclasses import dataclass
import functools
import os
import time
import logging
from typing import List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
import torch
import torchvision.transforms as T
from batchflow.client.s3_loader_factory import ImageFolderS3Loader
 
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


class BaseTensorSocketDataset(torch.utils.data.Dataset):
    """Base dataset with shared logic for TensorSocket S3-backed datasets."""

    def __init__(self,
                 dataset_dir: str, 
                 transform=None, 
                 logger: Optional[logging.Logger] = None):
        
        self.dataset_dir = dataset_dir
        self.transform = transform or T.ToTensor()
        self.executor = None
        self.logger = logger or logging.getLogger(__name__)
        s3_loader = self._init_s3_loader()
        self.samples = self._load_samples(s3_loader)   # defer to subclass
        self.s3_loader: Optional[ImageFolderS3Loader] = None

    # ---------------- Base utilities ----------------
    def __del__(self):
        if hasattr(self, "executor") and self.executor:
            self.executor.shutdown(wait=True)

    def _init_s3_loader(self) -> ImageFolderS3Loader:
        return ImageFolderS3Loader(dataset_location=self.dataset_dir,
                                   use_local_folder=False,
                                   num_workers=4,
                                   logger=self.logger)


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

        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else None
        
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
        
        iter_start = time.perf_counter()
        fetch_time = transform_time = cache_polling_time = 0.0
        batch_inputs = batch_labels = None
        batch_id, batch_indices = batch_metadata
        cache_hit = False

        # --- Try cache ---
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

        if batch_inputs is None or batch_labels is None:
            raise RuntimeError("Failed to load batch data")
        
        total_time = time.perf_counter() - iter_start

        return batch_inputs, batch_labels, DataloadMetrics(
            batch_id=batch_id,
            fetch_time=fetch_time,
            transform_time=transform_time,
            cache_hit=cache_hit,
            grpc_overhead=0.0,
            total_time=total_time,
            worker_id=worker_id,
            cache_length=0)

        # return (batch_inputs, batch_labels), DataloadMetrics(
        #     batch_id=batch_id,
        #     fetch_time=fetch_time,
        #     transform_time=transform_time,
        #     cache_hit=cache_hit,
        #     grpc_overhead=0.0,
        #     total_time=total_time,
        #     worker_id=worker_id,
        #     cache_length=0,
        #     cache_polling_time=cache_polling_time
        # )

    # ---------------- Abstract hook ----------------
    def _load_samples(self, s3_loader: ImageFolderS3Loader):
        """Implemented in subclass."""
        raise NotImplementedError


# ---------------- Specializations ----------------
class TensorSocketImageNetDataset(BaseTensorSocketDataset):
    def _load_samples(self, s3_loader: ImageFolderS3Loader):
        return s3_loader.load_sample_list()   # dict[class_name] -> list[blob_key]


class TensorSocketOpenImagesDataset(BaseTensorSocketDataset):
    def _load_samples(self, s3_loader: ImageFolderS3Loader):
        return s3_loader.load_openimages_sample_list()  # dict[class_idx or label] -> list[blob_key]
