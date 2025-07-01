import torch
import time
import redis
import lz4.frame
import numpy as np
import functools
import logging
from io import BytesIO
from typing import List, Tuple
from dataclasses import dataclass
# from disdl.s3_loader_factory import BaseS3Loader  # your factory class

logger = logging.getLogger(__name__)

@dataclass
class BatchMetadata:
    batch_id: str
    data_fetch_time: float
    preprocess_time: float
    cache_hit: bool
    grpc_get_overhead: float
    grpc_report_overhead: float
    other: float
    worker_id: str = None

    
class TorchS3Dataset(torch.utils.data.Dataset):
    def __init__(self, 
                 s3_loader):
        
        self.s3_loader = s3_loader
        self.samples = self.s3_loader.load_sample_list()
        pass
        
    def __len__(self) -> int:
        return sum(len(class_items) for class_items in self.samples.values())
    
    @functools.cached_property
    def _classed_items(self) -> List[Tuple[str, int]]:
        return [(blob, class_index)
            for class_index, blob_class in enumerate(self.samples)
            for blob in self.samples[blob_class]]
    
    def __getitem__(self, batch_metadata):
        iter_start = time.perf_counter()

        batch_data = batch_labels = None
        is_cache_hit = False
        fetch_time = transform_time = 0.0
        batch_id, batch_indices = batch_metadata

        # Load raw samples
        samples = [self._classed_items[idx] for idx in batch_indices]
        batch_data, batch_labels, s3_fetch_time, transform_time = self.s3_loader.load_batch(samples)
        fetch_time = s3_fetch_time

        convert_start = time.perf_counter()
        batch_data = torch.stack(batch_data)
        batch_labels = torch.tensor(batch_labels, dtype=torch.long)
        transform_time += time.perf_counter() - convert_start
    
        total_time = time.perf_counter() - iter_start

        return (batch_data, batch_labels), BatchMetadata(
            batch_id=batch_id,
            data_fetch_time=fetch_time,
            preprocess_time=transform_time,
            cache_hit=is_cache_hit,
            grpc_get_overhead=0.0,
            grpc_report_overhead=0.0,
            other=total_time - (fetch_time + transform_time),
            worker_id=None
        )