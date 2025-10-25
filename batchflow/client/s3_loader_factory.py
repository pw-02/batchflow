# batchflow/client/s3_loaders.py
from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any, Dict, List, Tuple, Optional

import boto3
from botocore.config import Config
import json
import logging
import os
import time
from PIL import Image

# ---------------------------------------------------------------------
# Shared S3 config (connection pooling + adaptive retries)
# ---------------------------------------------------------------------
S3_CONFIG = Config(
    max_pool_connections=32,
    retries={"max_attempts": 5, "mode": "adaptive"},
)

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class S3Url:
    bucket: str
    key: str

    @classmethod
    def parse(cls, url: str) -> "S3Url":
        if not url.startswith("s3://"):
            raise ValueError(f"Not an S3 URL: {url}")
        rest = url[len("s3://") :]
        bucket, _, key = rest.partition("/")
        return cls(bucket=bucket, key=key)

    def join(self, *parts: str) -> "S3Url":
        new_key = str(PurePosixPath(self.key).joinpath(*parts))
        return S3Url(bucket=self.bucket, key=new_key)

    def as_uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


class S3ClientFactory:
    """Lightweight client cache to avoid re-creating boto3 clients per loader."""
    _client: Optional[Any] = None

    @classmethod
    def get_client(cls):
        if cls._client is None:
            cls._client = boto3.client("s3", config=S3_CONFIG)
        return cls._client


# ---------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------
class BaseS3Loader(ABC):
    """Abstract base for S3-backed dataset loaders."""

    def __init__(
        self,
        dataset_location: str,
        num_workers: int = 8,
        logger: Optional[logging.Logger] = None,
    ):
        self.dataset_location = dataset_location.rstrip("/")
        self.num_workers = max(1, int(num_workers))
        self.logger = logger or logging.getLogger(__name__)

        s3url = S3Url.parse(self.dataset_location)
        self.s3_bucket = s3url.bucket
        self.s3_prefix = s3url.key.rstrip("/")
        self.s3_client = S3ClientFactory.get_client()

    @abstractmethod
    def load_sample_list(self) -> List[Tuple[str, int]]:
        """Enumerate available samples for this dataset."""
        raise NotImplementedError

    def load_samples(self, samples: List[Tuple[str, int]]) -> List[Tuple[Image.Image, int]]:
        """Fetch a batch of images in parallel and return (image, label) pairs."""
        t0 = time.perf_counter()
        bucket = self.s3_bucket
        client = self.s3_client

        def load_s3(key: str, label: int):
            try:
                obj = client.get_object(Bucket=bucket, Key=key)
                img = Image.open(BytesIO(obj["Body"].read())).convert("RGB")
            except Exception as e:
                self.logger.warning(f"[S3 FAIL] s3://{bucket}/{key}: {e}")
                img = Image.new("RGB", (224, 224))
            return img, label

        with ThreadPoolExecutor(max_workers=self.num_workers) as tp:
            out = list(tp.map(lambda s: load_s3(s[0], s[1]), samples))

        dt = time.perf_counter() - t0
        self.logger.debug(f"[Loader] fetched {len(samples)} samples in {dt:.3f}s")
        return out


# ---------------------------------------------------------------------
# ImageFolder loader (bucket/prefix/<class_name>/*.jpg)
# ---------------------------------------------------------------------
class ImageFolderS3Loader(BaseS3Loader):
    """ImageFolder-like layout on S3.

    S3 layout example:
        s3://bucket/datasets/imagenet/
            class_a/xxx.jpg
            class_a/yyy.png
            class_b/zzz.jpg
    """

    def load_sample_list(self) -> List[Tuple[str, int]]:
        # Try cached index first
        index_key = f"{self.s3_prefix}_paired_index.json"
        try:
            obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=index_key)
            pairs = json.loads(obj["Body"].read().decode("utf-8"))
            if isinstance(pairs, dict):
                label_map = {cls_name: i for i, cls_name in enumerate(sorted(pairs))}
                return [(k, label_map[c]) for c, keys in pairs.items() for k in keys]
            elif isinstance(pairs, list):
                return [tuple(p) for p in pairs]  # type: ignore
        except Exception:
            pass  # cache not found or invalid

        # Scan S3
        paginator = self.s3_client.get_paginator("list_objects_v2")
        classes: Dict[str, List[str]] = {}
        for page in paginator.paginate(Bucket=self.s3_bucket, Prefix=self.s3_prefix + "/"):
            for blob in page.get("Contents", []):
                key = blob["Key"]
                if key.lower().endswith((".jpg", ".jpeg", ".png")):
                    rel = key[len(self.s3_prefix) :].lstrip("/")
                    cls_name = rel.split("/")[0]
                    classes.setdefault(cls_name, []).append(key)

        label_map = {cls_name: i for i, cls_name in enumerate(sorted(classes))}
        pairs_out = [(k, label_map[c]) for c, keys in classes.items() for k in keys]

        # Write cache
        try:
            payload = json.dumps(pairs_out).encode("utf-8")
            self.s3_client.put_object(Bucket=self.s3_bucket, Key=index_key, Body=payload)
        except Exception as e:
            self.logger.debug(f"[Index] could not write index: {e}")

        return pairs_out


# ---------------------------------------------------------------------
# COCO-like loader (annotations JSON + image_root)
# ---------------------------------------------------------------------
class CocoFolderS3Loader(BaseS3Loader):
    """COCO-style loader (expects anno_file with 'images' & 'annotations')."""

    def __init__(
        self,
        anno_file: str,
        image_root: str,
        num_workers: int = 8,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(image_root, num_workers=num_workers, logger=logger)
        self.anno_file = anno_file

    def _load_annotations(self) -> Dict[str, Any]:
        ann_url = S3Url.parse(self.anno_file)
        obj = self.s3_client.get_object(Bucket=ann_url.bucket, Key=ann_url.key)
        return json.loads(obj["Body"].read().decode("utf-8"))

    def load_sample_list(self) -> List[Tuple[str, int]]:
        ann = self._load_annotations()
        images = {img["id"]: img["file_name"] for img in ann.get("images", [])}

        cat_ids = sorted({a["category_id"] for a in ann.get("annotations", [])})
        cat_to_idx = {cid: i for i, cid in enumerate(cat_ids)}

        pairs: List[Tuple[str, int]] = []
        for a in ann.get("annotations", []):
            img_id = a["image_id"]
            file_name = images.get(img_id)
            if not file_name:
                continue
            key_or_path = str(PurePosixPath(self.s3_prefix) / file_name)
            pairs.append((key_or_path, cat_to_idx[a["category_id"]]))

        self.logger.info(f"[COCO] Prepared {len(pairs)} (image, label) pairs across {len(cat_to_idx)} classes.")
        return pairs
