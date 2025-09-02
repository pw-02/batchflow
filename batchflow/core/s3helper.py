# ------------------- S3 Utilities -------------------
import io
import json
from typing import Dict, Union

import boto3
import boto3
from botocore.config import Config
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple, Union
from PIL import Image
import logging

class S3Url:
    def __init__(self, url: str):
        self._parsed = urlparse(url, allow_fragments=False)

    @property
    def bucket(self) -> str:
        return self._parsed.netloc

    @property
    def key(self) -> str:
        if self._parsed.query:
            return self._parsed.path.lstrip('/') + '?' + self._parsed.query
        return self._parsed.path.lstrip('/')

    @property
    def url(self) -> str:
        return self._parsed.geturl()


# ------------------- Abstract Base Loader -------------------
class BaseS3Loader(ABC):
    @abstractmethod
    def load_samples(self, samples: List[Tuple[str, int]]) -> List[Tuple[Image.Image, int]]:
        """Load and return data."""
        pass

    @abstractmethod
    def load_sample_list(self) -> Union[List[Tuple[str, int]], Dict[str, List[str]]]:
        """Load and return data or metadata (e.g., classes and keys)."""
        pass


class ImageFolderS3Loader(BaseS3Loader):
    def __init__(self, dataset_location: str, use_local_folder: bool = False, num_workers: int = 4, logger=None):
        self.dataset_location = dataset_location.rstrip('/') + '/'
        self.use_local_folder = use_local_folder
        self.s3_client = None
        s3_url = S3Url(self.dataset_location)
        self.s3_bucket = s3_url.bucket
        self.s3_prefix = s3_url.key
        self.num_workers = num_workers
        self.logger = logger or logging.getLogger("s3_loader")

    def _ensure_s3_client(self):
        if self.s3_client is None and not self.use_local_folder:
            self.s3_client = boto3.client("s3", config=Config(max_pool_connections=500))

    def load_sample_list(self) -> Union[List[Tuple[str, int]], Dict[str, List[str]]]:
        self._ensure_s3_client()
        index_key = f"{self.s3_prefix}_paired_index.json"
        try:
            obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=index_key)
            return json.loads(obj['Body'].read().decode('utf-8'))
        except Exception as e:
            self.logger.warning(f"Falling back to full scan for data location: {e}")

        samples: Dict[str, List[str]] = {}
        paginator = self.s3_client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=self.s3_bucket, Prefix=self.s3_prefix):
            for blob in page.get('Contents', []):
                key = blob['Key']
                if key.lower().endswith(('.jpg', '.jpeg', '.png')):
                    class_name = key[len(self.s3_prefix):].lstrip('/').split('/')[0]
                    samples.setdefault(class_name, []).append(key)

        self.s3_client.put_object(Bucket=self.s3_bucket, Key=index_key, Body=json.dumps(samples).encode('utf-8'))
        return samples

    def load_samples(self, samples: List[Tuple[str, int]]) -> List[Tuple[Image.Image, int]]:
        self._ensure_s3_client()

        def load_object(path: str, label: int):
            try:
                obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=path)
                return Image.open(io.BytesIO(obj["Body"].read())).convert("RGB"), label
            except Exception as e:
                self.logger.warning(f"[FETCH FAIL] {path}: {e}")
                return Image.new("RGB", (224, 224)), label  # fallback dummy

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            return list(executor.map(lambda s: load_object(s[0], s[1]), samples))