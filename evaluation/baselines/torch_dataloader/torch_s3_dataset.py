from concurrent.futures import ThreadPoolExecutor
import torch
import time
import functools
import logging
from typing import List, Optional, Tuple
from dataclasses import dataclass
# from disdl.s3_loader_factory import BaseS3Loader  # your factory class
import torchvision.transforms as T
from batchflow.client.s3_loader_factory import ImageFolderS3Loader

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


    
class TorchS3Dataset(torch.utils.data.Dataset):
    def __init__(self, 
                 dataset_dir,
                  logger: Optional[logging.Logger] = None,
                 transform=None):
        self.dataset_dir = dataset_dir
        self.logger = logger or logging.getLogger(__name__)
        self.transform = transform or T.ToTensor()
        s3_loader = self._init_s3_loader()
        if 'openimages' in dataset_dir:
            self.samples = s3_loader.load_openimages_sample_list()
        else:
            self.samples = s3_loader.load_sample_list()
        self.s3_loader: Optional[ImageFolderS3Loader] = None

      # --- helpers ---
    def _init_s3_loader(self) -> ImageFolderS3Loader:
        return ImageFolderS3Loader(dataset_location=self.dataset_dir,
                                   use_local_folder=False,
                                   num_workers=4,
                                   logger=self.logger)



    def __len__(self) -> int:
        return sum(len(class_items) for class_items in self.samples.values())

      
    @functools.cached_property
    def _classed_items(self) -> List[Tuple[str, int]]:
        """Deterministic mapping (blob_key, class_idx)."""
        classes = sorted(self.samples.keys())
        return [
            (blob, class_index)
            for class_index, cls in enumerate(classes)
            for blob in self.samples[cls]
        ]
    
    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label
    
    def __getitem__(self, batch_metadata):

        if self.s3_loader is None:
            self.s3_loader = self._init_s3_loader()

        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else None
    
        iter_start = time.perf_counter()
        fetch_time = 0.0
        transform_time = 0.0
        batch_inputs = batch_labels = None
        cache_hit = False

        batch_id, batch_indices = batch_metadata

        # Load raw samples
        sample_list = [self._classed_items[idx] for idx in batch_indices]
        fetch_start = time.perf_counter()
        batch_samples = self.s3_loader.load_samples(sample_list)
        fetch_time = time.perf_counter() - fetch_start

        batch_inputs = []
        batch_labels = []
        t0 = time.perf_counter()
        with ThreadPoolExecutor() as executor:
            transformed = list(executor.map(self.apply_transform, batch_samples))
        batch_inputs, batch_labels = zip(*transformed)
        batch_inputs = torch.stack(batch_inputs)
        batch_labels = torch.tensor(batch_labels, dtype=torch.long)
        transform_time = time.perf_counter() - t0

        total_time = time.perf_counter() - iter_start

        return (batch_inputs, batch_labels), DataloadMetrics(
            batch_id=batch_id,
            fetch_time=fetch_time,
            transform_time=transform_time,
            cache_hit=cache_hit,
            grpc_overhead=0.0,
            total_time=total_time,
            worker_id=worker_id,
            cache_length= 0,
            cache_polling_time=0.0

        )