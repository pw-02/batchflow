from abc import ABC, abstractmethod
from typing import List, Tuple, Any
import boto3
import torch
from PIL import Image
from io import BytesIO
from typing import List, Tuple
import time
from concurrent.futures import ThreadPoolExecutor
import torchvision.transforms as T
import logging
from urllib.parse import urlparse
import json
import logging as logger

from botocore.config import Config

config = Config(
    max_pool_connections=10  # adjust based on concurrency
)


class S3Url(object):
    def __init__(self, url):
        self._parsed = urlparse(url, allow_fragments=False)

    @property
    def bucket(self):
        return self._parsed.netloc

    @property
    def key(self):
        if self._parsed.query:
            return self._parsed.path.lstrip('/') + '?' + self._parsed.query
        else:
            return self._parsed.path.lstrip('/')

    @property
    def url(self):
        return self._parsed.geturl()


class BaseS3Loader(ABC):
    @abstractmethod
    def load_samples(self, samples: List[Tuple]) -> Tuple[Any, Any]:
        """
        Load and return data
        """
        pass

    @abstractmethod
    def load_sample_list(self, samples: List[Tuple]) -> Tuple[Any, Any, float, float]:
        """
        Load and return data, labels, and timing info.
        """
        pass

class ImageFolderS3Loader(BaseS3Loader):
    def __init__(self, dataset_location: str, use_local_folder=False, num_workers=4):
        self.dataset_location = dataset_location.rstrip('/') + '/'
        self.use_local_folder = use_local_folder
        self.s3_client = None  # Delay init
        self.s3_bucket = S3Url(self.dataset_location).bucket
        self.s3_prefix = S3Url(self.dataset_location).key
        self.num_workers = num_workers
    

    def _ensure_s3_client(self):
        if self.s3_client is None and not self.use_local_folder:
            # self.s3_client = boto3.client("s3")
            self.s3_client = boto3.client("s3", config=config)

    
    def load_sample_list(self) -> List[Tuple[str, int]]:
        self._ensure_s3_client()
        index_key = f"{self.s3_prefix}_paired_index.json"
        try:
            obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=index_key)
            return json.loads(obj['Body'].read().decode('utf-8'))
        except Exception as e:
            logger.warning(f"Falling back to full scan for data location: {e}")

        samples = {}
        paginator = self.s3_client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=self.s3_bucket, Prefix=self.s3_prefix):
            for blob in page.get('Contents', []):
                key = blob['Key']
                if key.lower().endswith(('.jpg', '.jpeg', '.png')):
                    class_name = key[len(self.s3_prefix):].lstrip('/').split('/')[0]
                    samples.setdefault(class_name, []).append(key)

        self.s3_client.put_object(Bucket=self.s3_bucket, Key=index_key, Body=json.dumps(samples).encode('utf-8'))
        return samples
    

    def load_samples(self, samples: List[Tuple]) -> dict:

        self._ensure_s3_client()

        def load_object(path, label):
            try:
                    obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=path)
                    return Image.open(BytesIO(obj["Body"].read())).convert("RGB"), label
            except Exception as e:
                logging.warning(f"[FETCH FAIL] {path}: {e}")
                # return Image.new("RGB", (224, 224)), label
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            batch_samples = list(executor.map(lambda s: load_object(s[0], s[1]), samples))

        return batch_samples
