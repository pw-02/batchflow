from abc import ABC, abstractmethod
import io
import os
from typing import Dict, List, Tuple, Any
import boto3
import pandas as pd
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
    def __init__(self, dataset_location: str, use_local_folder=False, num_workers=4, logger=None):
        
        self.dataset_location = dataset_location.rstrip('/') + '/'
        self.use_local_folder = use_local_folder
        self.s3_client = None  # Delay init
        self.s3_bucket = S3Url(self.dataset_location).bucket
        self.s3_prefix = S3Url(self.dataset_location).key
        self.num_workers = num_workers
        self.logger = logger or logging.getLogger(__name__)
    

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
            self.logger.warning(f"Falling back to full scan for data location: {e}")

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
                self.logger.warning(f"[FETCH FAIL] {path}: {e}")
                # return Image.new("RGB", (224, 224)), label
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            batch_samples = list(executor.map(lambda s: load_object(s[0], s[1]), samples))

        return batch_samples
    
    def load_openimages_sample_list(self) -> Dict[str, List[str]]:
        """
        Return dict: {label_name: [list of image s3_keys]} for OpenImages.
        """
        self._ensure_s3_client()

        index_key = f"{self.s3_prefix}_class_index.json"

        # --- Try cached index first ---
        try:
            obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=index_key)
            samples = json.loads(obj["Body"].read().decode("utf-8"))
            # self.logger.info(f"Loaded cached index with {len(samples)} classes.")
            self.logger.info(f"Indexed {sum(len(v) for v in samples.values())} images across {len(samples)} classes.")

            return samples
        except Exception as e:
            self.logger.warning(f"No cached index found, rebuilding: {e}")

        # --- Load annotation CSV ---
        ann_key = f"{self.s3_prefix}annotations/validation-annotations-human-imagelabels-boxable.csv"
        obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=ann_key)
        df = pd.read_csv(io.BytesIO(obj["Body"].read()))

        # Only keep positive labels
        # df = df[df["Confidence"] == 1]

        # --- List all images in S3 ---
        available_images = set()
        paginator = self.s3_client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.s3_bucket, Prefix=self.s3_prefix):
            for blob in page.get("Contents", []):
                key = blob["Key"]
                if key.lower().endswith((".jpg", ".jpeg", ".png")):
                    image_id = os.path.splitext(os.path.basename(key))[0]
                    available_images.add((image_id, key))

        image_map = dict(available_images)

        # --- Build class → list[image_keys] mapping ---
        samples: Dict[str, List[str]] = {}
        for row in df.itertuples(index=False):
            if row.ImageID in image_map:
                img_key = image_map[row.ImageID]
                samples.setdefault(row.LabelName, []).append(img_key)

        # --- Map labels to integers ---
        label_to_idx = {label: i for i, label in enumerate(sorted(samples))}
        samples: Dict[int, List[str]] = {
            label_to_idx[label]: imgs for label, imgs in samples.items()
        }
        # --- Save cached JSON ---
        self.s3_client.put_object(
            Bucket=self.s3_bucket,
            Key=index_key,
            Body=json.dumps(samples).encode("utf-8")
        )
        #find number of unique images
        unique_images = set()
        for imgs in samples.values():
            unique_images.update(imgs)
        self.logger.info(f"Indexed {len(unique_images)} images across {len(samples)} classes.")
        self.logger.info(f"Indexed {sum(len(v) for v in samples.values())} images across {len(samples)} classes.")
        return samples
    
class CocoFolderS3Loader():
        def __init__(self, 
                    anno_file: str,
                    image_root: str = None,
                    use_local_folder=False, 
                    num_workers=4, 
                    logger=None):
            self.anno_file = anno_file
            self.image_root = image_root
            self.use_local_folder = use_local_folder
            self.s3_client = None  # Delay init
            self.s3_bucket = S3Url(self.image_root).bucket
            self.s3_prefix = S3Url(self.image_root).key
            self.num_workers = num_workers
            self.logger = logger or logging.getLogger(__name__)
            self.ann = None

        def _ensure_s3_client(self):
            if self.s3_client is None and not self.use_local_folder:
                # self.s3_client = boto3.client("s3")
                self.s3_client = boto3.client("s3", config=config)
        
        def load_anno_file(self):
            self._ensure_s3_client()
            if self.anno_file.startswith("s3://"):
                s3_url = S3Url(self.anno_file)
                obj = self.s3_client.get_object(Bucket=s3_url.bucket, Key=s3_url.key)
                anno_data = json.loads(obj['Body'].read().decode('utf-8'))
            else:
                with open(self.anno_file, 'r') as f:
                    anno_data = json.load(f)
            return anno_data

        def load_sample_list(self):
            self._ensure_s3_client()
            if self.ann is None:
                return self.load_anno_file()
            
            # return 
            
            # self.idx = {}  # map str image_id from dataset to int ids
            # i = 0
            # for ann in self.ann:
            #     image_id = ann["image_id"]
            #     if image_id not in self.idx.keys():
            #         self.idx[image_id] = i
            #         i += 1
            # return self.idx


        def load_samples(self, image_paths: List[str]) -> dict:
            self._ensure_s3_client()

            def load_object(path):
                try:
                        obj = self.s3_client.get_object(Bucket=self.s3_bucket, Key=path)
                        return Image.open(BytesIO(obj["Body"].read())).convert("RGB")
                except Exception as e:
                    self.logger.warning(f"[FETCH FAIL] {path}: {e}")
                    # return Image.new("RGB", (224, 224)), label
            
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                images = list(executor.map(lambda s: load_object(s), image_paths))
            return images


if __name__ == "__main__":
    # Example usage
    # loader = ImageFolderS3Loader("s3://openimagesbf/openimages/validation")
    # samples = loader.load_openimages_sample_list()
    loader = CocoFolderS3Loader(
        anno_file="s3://coco-dataset/albefannotations/coco_train.json",
        image_root="s3://coco-dataset"
    )
    samples = loader.load_sample_list()
