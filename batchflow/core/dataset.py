import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Deque, Set
import boto3
from omegaconf import OmegaConf
from batchflow.core.utils import S3Url

class Dataset:
    def __init__(self, name: str, path: str, batch_size: int, num_partitions: int = 1, 
                 shuffle: bool = False, drop_last: bool = False, 
                 use_compression: bool = True,
                 transform_pipeline: Optional[List[Dict[str, Any]]] = None,
                 trim_to_batches: Optional[int] = 400,
                 logger: Optional[logging.Logger] = None):
        
        self.name = name
        self.path = path.rstrip('/') + '/' if path.startswith("s3://") else path
        self.using_s3 = self.path.startswith("s3://")
        self.batch_size = batch_size
        self.num_partitions = num_partitions
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.logger = logger or logging.getLogger(__name__)
        self.samples = self._load_samples()
        self.num_samples = sum(len(v) for v in self.samples.values())
        self._classed_items = self._build_classed_items()
        self.partitions = self._create_partitions()
        self.transform_pipeline = transform_pipeline or []
        self.transform_pipeline_json = self._transform_pipeline_json()
        self.use_compression = use_compression
        if trim_to_batches is not None:
            self.trim_to_batches(trim_to_batches)
        pass

    def trim_to_batches(self, n_batches: int):
        """
        Trim the dataset so it only contains enough samples for n_batches.

        Args:
            n_batches (int): Number of batches to keep. 
                             Dataset is truncated to n_batches * batch_size samples.
        """
        max_samples = n_batches * self.batch_size
        if max_samples > len(self._classed_items):
            self.logger.warning(
                f"Requested {n_batches} batches ({max_samples} samples), "
                f"but dataset only has {len(self._classed_items)} samples. "
                f"Keeping full dataset instead."
            )
            return

        # Trim classed items
        self._classed_items = self._classed_items[:max_samples]
        self.num_samples = len(self._classed_items)

        # Rebuild partitions
        self.partitions = self._create_partitions()

        self.logger.info(
            f"Trimmed dataset to {n_batches} batches ({self.num_samples} samples)."
        )


    def _load_samples(self) -> Dict[str, List[str]]:
        if self.using_s3:
            return self._get_samples_from_s3()
        else:
            return self._get_samples_from_disk()

    def _get_samples_from_disk(self) -> Dict[str, List[str]]:
        path = Path(self.path)
        index_file = path / "samples.json"
        if index_file.exists():
            return json.loads(index_file.read_text())

        samples = {}
        for class_dir in sorted(path.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            for img_path in class_dir.rglob("*"):
                if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    samples.setdefault(class_name, []).append(str(img_path.resolve()))

        index_file.write_text(json.dumps(samples))
        self.logger.info(f"Generated index at {index_file}")
        return samples

    def _get_samples_from_s3(self) -> Dict[str, List[str]]:
        import botocore
        s3_client = boto3.client('s3')
        s3_bucket = S3Url(self.path).bucket
        s3_prefix = S3Url(self.path).key
        index_key = f"{s3_prefix}samples.json"

        try:
            obj = s3_client.get_object(Bucket=s3_bucket, Key=index_key)
            return json.loads(obj['Body'].read().decode('utf-8'))
        except botocore.exceptions.ClientError:
            self.logger.warning(f"No existing S3 index found at {index_key}, scanning bucket.")

        samples = {}
        paginator = s3_client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=s3_bucket, Prefix=s3_prefix):
            for blob in page.get('Contents', []):
                key = blob['Key']
                if key.lower().endswith(('.jpg', '.jpeg', '.png')):
                    class_name = key[len(s3_prefix):].lstrip('/').split('/')[0]
                    samples.setdefault(class_name, []).append(key)

        s3_client.put_object(Bucket=s3_bucket, Key=index_key, Body=json.dumps(samples).encode('utf-8'))
        self.logger.info(f"Created S3 index at {index_key}")
        return samples

    def _build_classed_items(self) -> List[Tuple[str, int]]:
        items = []
        for class_idx, class_name in enumerate(sorted(self.samples)):
            for blob in self.samples[class_name]:
                items.append((blob, class_idx))
        return items

    def get_samples(self, indices: List[int]) -> List[Tuple[str, int]]:
        return [self._classed_items[i] for i in indices]

    def __len__(self) -> int:
        return len(self._classed_items)

    def _create_partitions(self) -> List[List[int]]:
        total_items = len(self._classed_items)
        indices = list(range(total_items))
        if self.shuffle:
            random.shuffle(indices)
        partitions = [[] for _ in range(self.num_partitions)]
        base_size = (total_items // self.num_partitions) // self.batch_size * self.batch_size
        current_partition = 0
        for idx in indices:
            if len(partitions[current_partition]) >= base_size:
                partitions[self.num_partitions - 1].append(idx)
            else:
                partitions[current_partition].append(idx)
            current_partition = (current_partition + 1) % self.num_partitions
        return partitions

    def calc_num_batches_per_epoch(self):
        # Calculate the number of batches
        if self.drop_last:
            return self.num_samples // self.batch_size
        else:
            return (self.num_samples + self.batch_size - 1) // self.batch_size

    def _transform_pipeline_json(self):
        if isinstance(self.transform_pipeline, str):
            return self.transform_pipeline
        if isinstance(self.transform_pipeline, dict):
            return json.dumps(self.transform_pipeline)
        else:
            return json.dumps(OmegaConf.to_container(self.transform_pipeline, resolve=True))

    def get_details(self):
        return {
            "name": self.name,
            "path": self.path,
            "batch_size": self.batch_size,
            "num_partitions": self.num_partitions,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            "num_samples": self.num_samples,
            "num_batches": self.calc_num_batches_per_epoch(),
            "transform_pipeline": self._transform_pipeline_json(),
            "use_compression": self.use_compression
        }