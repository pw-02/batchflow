import functools
import os
import time
import logging
from typing import List, Optional, Tuple, Callable, Union
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from torch import Tensor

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
            ann_file: List[str],
            image_root: str,
            image_transform: Callable[[Image.Image], Tensor],
            text_transform: Callable[[Union[List[str], str]], Tensor],
            total_jobs: int,
            cache_host: str = "localhost", 
            cache_port: int = 6379,
            use_compression: bool = True, 
            synchronized_mode: bool = True,
            logger: Optional[logging.Logger] = None
        ) -> None:

        Self.dataset_dir = dataset_dir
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


