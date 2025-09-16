import functools
from io import BytesIO
import os
import time
import logging
from typing import List, Optional, Tuple, Callable, Union
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from torch import Tensor

import torch
from torch.nn.utils.rnn import pad_sequence
import torchvision.transforms as T
import redis
from batchflow.client.s3_loader_factory import CocoFolderS3Loader
from workloads.baselines.coordl.data.common import (
    DataloadMetrics,
    deserialize, 
    get_cached_batch,
    serialize,
    set_cached_batch_if_absent,
    decrement_and_maybe_evict,
    compress
)


class RetrievalTrainingDataset(torch.utils.data.Dataset):
    """
    Create the training dataset for Retrieval task.

    Args:
        ann_file (List[str]): The paths to training annotation json files.
        image_root (str): The path to image data directory.
        image_transform (Callable[[Image.Image], Tensor]): Image data transform.
        text_transform (Callable[[Union[List[str], str]], Tensor]): Text data transform.

    Dataset Outputs:
        image (Tensor): Transformed image input tensor of shape (C, H, W).
        caption (Tensor): Transformed text token input ids.
        idx (int): The unique identifier for the image.
    """
    def __init__(
            self,
            dataset_dir:str,
            image_transform: Callable[[Image.Image], Tensor],
            text_transform: Callable[[Union[List[str], str]], Tensor],
            total_jobs: int,
            cache_host: str = "localhost", 
            cache_port: int = 6379,
            use_compression: bool = True, 
            synchronized_mode: bool = True,
            logger: Optional[logging.Logger] = None
        ) -> None:
        self.dataset_dir = dataset_dir
        self.total_jobs = total_jobs
        self.image_transform = image_transform
        self.text_transform = text_transform
        self.use_cache = bool(cache_host and cache_port)
        self.cache_host = cache_host
        self.cache_port = cache_port
        self.use_compression = use_compression
        self.synchronized_mode = synchronized_mode
        self.redis_client: Optional[redis.StrictRedis] = None
        self.executor = None
        self.logger = logger or logging.getLogger(__name__)

        s3_loader = self._init_s3_loader()
        self.ann = s3_loader.load_sample_list()
        self.s3_loader: Optional[CocoFolderS3Loader] = None
        self.idx = {}  # map str image_id from dataset to int ids
        i = 0
        for ann in self.ann:
            image_id = ann["image_id"]
            if image_id not in self.idx.keys():
                self.idx[image_id] = i
                i += 1

    def _init_s3_loader(self) -> CocoFolderS3Loader:
        return CocoFolderS3Loader(anno_file=self.dataset_dir,
                                   image_root=self.dataset_dir,
                                   use_local_folder=False,
                                   num_workers=4,
                                   logger=self.logger)
    
    def _ensure_cache(self) -> None:
        if self.use_cache and self.redis_client is None:
            self.redis_client = redis.StrictRedis(host=self.cache_host, port=self.cache_port)
    
    def __len__(self) -> int:
        return len(self.ann)
    
    # def serialize(self, data, use_compression: bool) -> bytes:
    #     with BytesIO() as buffer:
    #         torch.save(data, buffer)
    #         return compress(buffer.getvalue(), use_compression)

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
            images, text, text_atts, idx = deserialize(cached_batch, self.use_compression)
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
                images, text, text_atts, idx = deserialize(cached_batch, self.use_compression)
                transform_time += time.perf_counter() - t0

        if not cached_batch:
            # --- Owner loads & transforms ---
            fetch_start = time.perf_counter()
            #get all images paths that neeed to be loaded
            image_paths = [self.ann[idx]["image"] for idx in batch_indices]
            image_list = self.s3_loader.load_samples(image_paths)
            caption_list = [self.ann[idx]["caption"] for idx in batch_indices]
            idx_list = [self.idx[self.ann[idx]["image_id"]] for idx in batch_indices]
            fetch_time += time.perf_counter() - fetch_start

            t0 = time.perf_counter()
            image_list = list(self.executor.map(self.image_transform, image_list))
            caption_list = list(self.executor.map(self.text_transform, caption_list))

            images = torch.stack(image_list, dim=0)
            text = pad_sequence(caption_list, batch_first=True)
            text_atts = (text != 0).type(torch.long)
            idx = Tensor(idx_list).type(torch.long)

            transform_time += time.perf_counter() - t0

            if self.use_cache:
                cache_start = time.perf_counter()
                serialized_batch = serialize((images, text, text_atts, idx), self.use_compression)
               
                set_cached_batch_if_absent(self.redis_client, batch_id, serialized_batch,
                                           max_retries=2, retry_interval=0.1, logger=self.logger)
                transform_time += time.perf_counter() - cache_start

        if self.use_cache:
            decrement_and_maybe_evict(self.redis_client, batch_id, self.total_jobs, self.logger)

        if images is None or text is None or text_atts is None or idx is None:
            raise RuntimeError("Failed to load batch data")
        
        total_time = time.perf_counter() - iter_start
    
        return (images, text, text_atts, idx), DataloadMetrics(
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


        