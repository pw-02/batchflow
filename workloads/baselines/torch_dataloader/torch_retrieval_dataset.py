import functools
from io import BytesIO
import os
import time
import logging
from typing import List, Optional, Tuple, Callable, Union
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from attr import dataclass
from torch import Tensor

import torch
from torch.nn.utils.rnn import pad_sequence
import torchvision.transforms as T
import redis
from batchflow.client.s3_loader_factory import CocoFolderS3Loader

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
            logger: Optional[logging.Logger] = None
        ) -> None:
        self.dataset_dir = dataset_dir
        self.image_transform = image_transform
        self.text_transform = text_transform
        self.redis_client: Optional[redis.StrictRedis] = None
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
    
    def __len__(self) -> int:
        return len(self.ann)
    
        
    def apply_image_transform(self, img):
        return self.image_transform(img)
    
    def apply_text_transform(self, text):
        return self.text_transform(text)

    def __getitem__(self, batch_metadata):
        if self.s3_loader is None:
            self.s3_loader = self._init_s3_loader()

        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else None


        iter_start = time.perf_counter()
        fetch_time = 0.0
        transform_time = 0.0
        batch_id, batch_indices = batch_metadata
        cache_hit = False

        # --- Owner loads & transforms ---
        fetch_start = time.perf_counter()
        #get all images paths that neeed to be loaded
        image_paths = [self.ann[idx]["image"] for idx in batch_indices]
        image_list = self.s3_loader.load_samples(image_paths)
        caption_list = [self.ann[idx]["caption"] for idx in batch_indices]
        idx_list = [self.idx[self.ann[idx]["image_id"]] for idx in batch_indices]
        fetch_time += time.perf_counter() - fetch_start

        t0 = time.perf_counter()
        with ThreadPoolExecutor() as executor:
            image_list = list(executor.map(self.apply_image_transform, image_list))
        
        with ThreadPoolExecutor() as executor:
            caption_list = list(executor.map(self.apply_text_transform, caption_list))

        images = torch.stack(image_list, dim=0)
        text = pad_sequence(caption_list, batch_first=True)
        text_atts = (text != 0).type(torch.long)
        idx = Tensor(idx_list).type(torch.long)

        transform_time += time.perf_counter() - t0
        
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
            cache_length= 0,
            cache_polling_time=0.0
        )


        