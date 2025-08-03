from concurrent.futures import ThreadPoolExecutor
import torch
import time
import redis
import lz4.frame
import numpy as np
import functools
import logging
from io import BytesIO
from typing import List, Optional, Tuple
from dataclasses import dataclass
import torchvision.transforms as T
from batchflow.client.s3_loader_factory import ImageFolderS3Loader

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
    

    
class CoorDLDataset(torch.utils.data.Dataset):
    def __init__(self, 
                 job_id, 
                 dataset_name,
                 dataset_dir,
                 total_jobs,
                 transform=None,
                 cache_host="localhost", 
                 cache_port=6379,
                 ssl=False, 
                 use_compression=True,
                 syncronized_mode=True):
        
        self.job_id = job_id
        self.use_compression = use_compression
        self.syncronized_mode = syncronized_mode
        self.total_jobs = total_jobs
        self.use_cache = bool(cache_host and cache_port)
        self.cache_host = cache_host
        self.cache_port = cache_port
        self.ssl = ssl
        self.redis_client = None
        self.transform = transform or T.ToTensor()
        self.dataset_name = dataset_name
        self.dataset_dir = dataset_dir
        s3_loader = self._init_s3_loader()
        self.samples = s3_loader.load_sample_list()
        self.s3_loader = None
        
    def __getstate__(self):
        state = self.__dict__.copy()
        del state['redis_client']  # Remove the Redis connection before pickling
        return state
    
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.redis_client = redis.StrictRedis(host=self.cache_host, port=self.cache_port, ssl=self.ssl)
    
    def _init_s3_loader(self):
        if 'imagenet' in self.dataset_name.lower() or 'cifar' in self.dataset_name.lower():
            return ImageFolderS3Loader(dataset_location=self.dataset_dir)
        else:
            raise ValueError(f"Unknown dataset type: {self.dataset_name}")
        
    def _initialize_cache_client(self):
        """Initialize Redis cache client if not already connected."""
        if self.redis_client is None:
            self.redis_client = redis.StrictRedis(host=self.cache_host, port=self.cache_port, ssl=self.ssl)

    def get_cached_batch(self, batch_key: str, max_retries=1, retry_interval=0.5) -> Optional[bytes]:
        if not self.use_cache:
            return None

        attempt = 0
        while attempt <= max_retries:
            try:
                cached = self.cache.get(batch_key)
                if cached:
                    return cached
            except Exception as e:
                logging.debug(f"[RETRY {attempt}] Failed to get batch '{batch_key}' from cache: {e}")
                time.sleep(retry_interval)
            attempt += 1
        return None
    
    
    def decompress(self, data: bytes) -> bytes:
        return lz4.frame.decompress(data) if self.use_compression else data

    def compress(self, data: bytes) -> bytes:
        return lz4.frame.compress(data) if self.use_compression else data


    def deserialize(self, data: bytes) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.decompress(data)
        with BytesIO(data) as buffer:
            return torch.load(buffer)

            
    def serialize(self, inputs: torch.Tensor, labels: torch.Tensor) -> bytes:
        with BytesIO() as buffer:
            torch.save((inputs, labels), buffer)
            return self.compress(buffer.getvalue())
    
    def set_cached_batch(self, batch_id: str, minibatch: bytes, max_retries: int = 0, retry_interval: float = 0.1) -> bool:
        self._initialize_cache_client()
        retries = 0
        while retries <= max_retries:
            try:
                self.redis_client.set(batch_id, minibatch)
                return True
            except Exception as e:
                logger.debug(f"[RETRY {retries}] Failed to cache batch '{batch_id}': {e}")
                retries += 1
                if retries <= max_retries:
                    time.sleep(retry_interval)
        logger.warning(f"Failed to cache batch '{batch_id}' after {max_retries} retries.")
        return False
    
    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label

    def __len__(self) -> int:
        return sum(len(class_items) for class_items in self.samples.values())
    
    @functools.cached_property
    def _classed_items(self) -> List[Tuple[str, int]]:
        return [(blob, class_index)
            for class_index, blob_class in enumerate(self.samples)
            for blob in self.samples[blob_class]]
    
    def __getitem__(self, batch_metadata):
        if self.s3_loader is None:
            self.s3_loader = self._init_s3_loader()
            
        iter_start = time.perf_counter()

        batch_inputs = batch_labels = None
        fetch_time = transform_time = 0.0

        batch_id, batch_indices, is_batch_owner = batch_metadata

        # Try fetching batch from cache
        fetch_start = time.perf_counter()
        cached_batch = self.get_cached_batch(batch_id)
        fetch_time = time.perf_counter() - fetch_start

        if cached_batch:
            cache_hit = True
            transform_start = time.perf_counter()
            batch_inputs, batch_labels = self.deserialize(cached_batch)
            transform_time = time.perf_counter() - transform_start

        elif is_batch_owner or not self.syncronized_mode:
            # Load raw samples
            cache_hit = False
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

            # If owner, encode + cache it
            if is_batch_owner:
                cache_start = time.perf_counter()
                serialized_batch = self.serialize(batch_inputs, batch_labels)
                self.set_cached_batch(batch_id, serialized_batch, max_retries=2)
                transform_time += time.perf_counter() - cache_start
        else:
            # Wait until peer caches it
            wait_start = time.perf_counter()
            cached_batch = self.get_cached_batch(batch_id, max_retries=np.inf, retry_interval=0.25)
            fetch_time = time.perf_counter() - wait_start
            cache_hit = True
            transform_start = time.perf_counter()
            batch_inputs, batch_labels = self.deserialize(cached_batch)
            transform_time = time.perf_counter() - transform_start

        # Redis access tracking
        access_key = f"access_tracker:{batch_id}"
        # access_count = int(self.redis_client.get(access_key) or 0) + 1
        # self.redis_client.set(access_key, access_count)
        access_count = self.redis_client.incr(access_key)

        if self.total_jobs > 0 and access_count >= self.total_jobs:
            logger.info(f"Evicting batch {batch_id} after {access_count} accesses (expected {self.total_jobs})")
            self.redis_client.delete(batch_id)
            self.redis_client.delete(access_key)
            
        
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
