from __future__ import annotations

# Standard library
import functools
import io
import json
import logging
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from typing import List, Optional, Tuple, Dict, TypeVar
from urllib.parse import urlparse

# Third-party libraries
import boto3
import botocore.config
import lz4.frame
import numpy as np
import PIL
import PIL.Image as Image
import redis
import torch
import torchvision.transforms as T

# Local / project imports
from batchflow.client.s3_loader_factory import ImageFolderS3Loader
# from disdl.s3_loader_factory import BaseS3Loader  # your factory class
 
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


class TensorSocketImageNetDataset(torch.utils.data.Dataset):
    def __init__(self, 
                job_id: str,
                dataset_name: str,
                dataset_dir: str,
                transform=None,
                logger: Optional[logging.Logger] = None):
        
        self.job_id = job_id
        self.dataset_name = dataset_name
        self.dataset_dir = dataset_dir
        self.transform = transform or T.ToTensor()
        self.executor = None
        # Discover samples and delay loader construction until first use
        s3_loader = self._init_s3_loader()
        self.samples = s3_loader.load_sample_list()  # dict[class_name] -> list[blob_key]
        self.s3_loader: Optional[ImageFolderS3Loader] = None
        self.logger = logger or logging.getLogger(__name__)

    # --- helpers ---
    def _init_s3_loader(self) -> ImageFolderS3Loader:
        name = self.dataset_name.lower()
        if "imagenet" in name or "cifar" in name:
            return ImageFolderS3Loader(dataset_location=self.dataset_dir)
        raise ValueError(f"Unknown dataset type: {self.dataset_name}")
    
     # --- transforms & indexing ---
    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label

    def __len__(self) -> int:
        return sum(len(v) for v in self.samples.values())












    def check_s3_client(self):
        if self.s3_client is None:
            self.s3_client = boto3.client('s3', config=botocore.config.Config(
                max_pool_connections=100))
            

    @functools.cached_property
    def _classed_items(self) -> List[Tuple[str, int]]:
        return [(blob, class_index)
            for class_index, blob_class in enumerate(self.samples)
            for blob in self.samples[blob_class]]
    def record_metrics(self, line):

        file_name = os.path.join(self.log_dir, 'tensordataset.csv')

        # folder_exists = os.path.isdir(self.log_dir)
        # if folder_exists:
        file_exists = os.path.isfile(file_name)
        with open(file_name, mode='a', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=line.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(line)
    
    def _get_sample_list_from_s3(self, use_index_file=True, images_only=True) -> Dict[str, List[str]]:
        s3_client = boto3.client('s3')

        index_file_key = f"{self.s3_prefix}_paired_index.json"
        paired_samples = {}

        if use_index_file:
            try:
                index_object = s3_client.get_object(Bucket=self.s3_bucket, Key=index_file_key)
                file_content = index_object['Body'].read().decode('utf-8')
                paired_samples = json.loads(file_content)
                return paired_samples
            except Exception as e:
                print(f"Error reading index file '{index_file_key}': {e}")

        paginator = s3_client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=self.s3_bucket, Prefix=self.s3_prefix):
            for blob in page.get('Contents', []):
                blob_path = blob.get('Key')
                
                if blob_path.endswith("/"):
                    continue  # Skip folders
                
                stripped_path = blob_path[len(self.s3_prefix):].lstrip("/")
                if stripped_path == blob_path:
                    continue  # No matching prefix, skip

                if images_only and not blob_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue  # Skip non-image files
                
                if 'index.json' in blob_path:
                    continue  # Skip index file

                blob_class = stripped_path.split("/")[0]
                if blob_class not in paired_samples:
                    paired_samples[blob_class] = []
                paired_samples[blob_class].append(blob_path)

        if use_index_file and paired_samples:
            s3_client.put_object(
                Bucket=self.s3_bucket,
                Key=index_file_key,
                Body=json.dumps(paired_samples, indent=4).encode('utf-8')
            )

        return paired_samples
    
    def __len__(self) -> int:
        return sum(len(class_items) for class_items in self.samples.values())
    

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        batch_id, batch_indices = idx
        # batch_indices = self._classed_items[idx][0]  # Simplified for demonstration
        start_loading_time = time.perf_counter()
        samples, labels, cache_hit_count = self.fetch_batch_data(batch_indices)
        start_transformation_time  = time.perf_counter()

        start_transformation_time = time.perf_counter()
        if self.transform is not None:
            for i in range(len(samples)):
                samples[i] = self.transform(samples[i])        
        transformation_time =  time.perf_counter() - start_transformation_time
        # Convert to tensors
        samples= torch.stack(samples)
        labels = torch.tensor(labels)
        data_fetch_time  = time.perf_counter() - start_loading_time - transformation_time
        self.record_metrics({'s3': self.s3_data_dir, 'batch_id': batch_id, 'data_fetch_time': data_fetch_time, 'transformation_time': transformation_time, 'cache_hit_count': cache_hit_count, 'total_time': data_fetch_time + transformation_time})
        return samples, labels

        # return samples, labels,batch_id,data_fetch_time,transformation_time

    def fetch_batch_data(self, batch_indices: List[str]):
        data_samples, labels = [], []
        cache_hits = 0
        if self.using_local_folder:
            data = None
            for idx in batch_indices:
                data_path, label = self._classed_items[idx]
                if self.use_cache:
                    data = self.fetch_item_from_cache(idx)
                if data is not None:
                    cache_hits += 1
                else:
                    data_path = os.path.join('data/cifar10/', data_path) 
                    # with open(data_path, 'rb') as f:
                    data = Image.open(data_path)
                    if self.use_cache:
                        self.put_item_in_cache(idx, data)
                data_samples.append(data.convert("RGB") )
                labels.append(label)
            return data_samples, labels, cache_hits
        else:
            self.check_s3_client()
            with ThreadPoolExecutor() as executor:
                futures = {executor.submit(self.get_data_sample, idx): idx for idx in batch_indices}
                for future in as_completed(futures):
                    data_sample, label, cahe_hit = future.result()
                    if cahe_hit:
                        cache_hits += 1
                    data_samples.append(data_sample)
                    labels.append(label)
            return data_samples, labels, cache_hits
        

    def _initialize_cache_client(self):
        """Initialize Redis cache client if not already connected."""
        if self.cache_client is None:
            # self.cache_client = redis.StrictRedis(host=self.cache_host, port=self.cache_port)
            if self.ssl:
                self.cache_client = redis.StrictRedis(host=self.cache_host, port=self.cache_port, ssl=True)
            else:
                self.cache_client = redis.StrictRedis(host=self.cache_host, port=self.cache_port)

    def fetch_item_from_cache(self, idx: int):
          self._initialize_cache_client()
          byte_image = self.cache_client.get(idx)
          if byte_image is None:
                return None
          byteImgIO = io.BytesIO(byte_image)
          data = Image.open(byteImgIO)
          return data
    
    def put_item_in_cache(self, idx: int, data):
        self._initialize_cache_client()
        # Serialize the image using BytesIO
        img_byte_arr = BytesIO()
        data.save(img_byte_arr, format='PNG')  # Save as PNG to the byte array
        img_byte_arr.seek(0)  # Reset pointer to the start of the byte array
        self.cache_client.set(idx, img_byte_arr.read())

    def get_data_sample(self,idx) -> tuple:  
        data_path, label = self._classed_items[idx]
        cache_hit = False
        if self.use_cache:
            data = self.fetch_item_from_cache(idx)
            cache_hit = True
        else:
            obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=data_path)
            data = Image.open(BytesIO(obj['Body'].read()))
            if self.use_cache:
                self.put_item_in_cache(idx, data)
        return data.convert("RGB"), label, cache_hit

    def fetch_image_from_s3(self, data_path):
        if self.s3_client is None:
            self.s3_client = boto3.client('s3')
        obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=data_path)
        img_data = obj['Body'].read()
        image = Image.open(io.BytesIO(img_data)) #.convert('RGB')
        return image
    
    def _get_sample_list_from_s3(self, use_index_file=True, images_only=True) -> Dict[str, List[str]]:
        s3_client = boto3.client('s3')

        index_file_key = f"{self.s3_prefix}_paired_index.json"
        paired_samples = {}

        if use_index_file:
            try:
                index_object = s3_client.get_object(Bucket=self.s3_bucket, Key=index_file_key)
                file_content = index_object['Body'].read().decode('utf-8')
                paired_samples = json.loads(file_content)
                return paired_samples
            except Exception as e:
                print(f"Error reading index file '{index_file_key}': {e}")

        paginator = s3_client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=self.s3_bucket, Prefix=self.s3_prefix):
            for blob in page.get('Contents', []):
                blob_path = blob.get('Key')
                
                if blob_path.endswith("/"):
                    continue  # Skip folders
                
                stripped_path = blob_path[len(self.s3_prefix):].lstrip("/")
                if stripped_path == blob_path:
                    continue  # No matching prefix, skip

                if images_only and not blob_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue  # Skip non-image files
                
                if 'index.json' in blob_path:
                    continue  # Skip index file

                blob_class = stripped_path.split("/")[0]
                if blob_class not in paired_samples:
                    paired_samples[blob_class] = []
                paired_samples[blob_class].append(blob_path)

        if use_index_file and paired_samples:
            s3_client.put_object(
                Bucket=self.s3_bucket,
                Key=index_file_key,
                Body=json.dumps(paired_samples, indent=4).encode('utf-8')
            )

        return paired_samples
       