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

    
class TorchS3Dataset(torch.utils.data.Dataset):
    def __init__(self, 
                 dataset_name,
                 dataset_dir,
                 transform=None):
        self.dataset_name = dataset_name
        self.dataset_dir = dataset_dir
        self.transform = transform or T.ToTensor()
        s3_loader = self._init_s3_loader()
        self.samples = s3_loader.load_sample_list()
        self.s3_loader = None



    def _init_s3_loader(self):
        if 'imagenet' in self.dataset_name.lower() or 'cifar' in self.dataset_name.lower():
            return ImageFolderS3Loader(dataset_location=self.dataset_dir)
        else:
            raise ValueError(f"Unknown dataset type: {self.dataset_name}")



    def __len__(self) -> int:
        return sum(len(class_items) for class_items in self.samples.values())

    @functools.cached_property
    def _classed_items(self) -> List[Tuple[str, int]]:
        return [(blob, class_index)
            for class_index, blob_class in enumerate(self.samples)
            for blob in self.samples[blob_class]
            ]
    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label
    
    def __getitem__(self, batch_metadata):

        if self.s3_loader is None:
            self.s3_loader = self._init_s3_loader()

   
        iter_start = time.perf_counter()

        batch_inputs = batch_labels = None
        cache_hit = False
        fetch_time = transform_time = 0.0
        batch_id, batch_indices = batch_metadata

        # Load raw samples
        sample_list = [self._classed_items[idx] for idx in batch_indices]
        fetch_start = time.perf_counter()
        batch_samples = self.s3_loader.load_samples(sample_list)
        fetch_time = time.perf_counter() - fetch_start

        batch_inputs = []
        batch_labels = []
        transform_start = time.perf_counter()
        with ThreadPoolExecutor() as executor:
            results = list(executor.map(self.apply_transform, batch_samples))
        batch_inputs, batch_labels = zip(*results)
        batch_inputs = torch.stack(batch_inputs)
        batch_labels = torch.tensor(batch_labels, dtype=torch.long)
        transform_time = time.perf_counter() - transform_start

        total_time = time.perf_counter() - iter_start

        return (batch_inputs, batch_labels), DataloadMetrics(
            batch_id=batch_id,
            fetch_time=fetch_time,
            transform_time=transform_time,
            cache_hit=cache_hit,
            grpc_overhead=0.0,
            total_time=total_time,
            worker_id=None
        )