
import json
import boto3
import functools
from typing import List
from disdl.utils.utils import S3Url

class ImageFolderDataset:
    
    def __init__(self, path: str, batch_size, num_partitions, shuffle, drop_last, pipeline=None):
        self.path = path
        self.pipeline = pipeline
        self.batch_size = batch_size
        self.num_partitions = num_partitions
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.s3_bucket = None
        #check if it is an s3 path or a local path
        if path.startswith("s3://"):
           self.path  = self.path.rstrip('/') + '/'
           self.samples = self._get_samples_from_s3()
           self.s3_bucket = S3Url(self.path).bucket
        else:
            self.samples = self._get_samples_from_disk()
        # self.partitions = self._create_partitions()  # Default to 10 partition
        self.partitions = self._create_partitions()  # Create partitions based on the number of partitions specified

    def _get_samples_from_disk(self):
        index_file = self.path / "samples.json"
        if index_file.exists():
            return json.loads(index_file.read_text())

        samples = {}
        for class_dir in sorted(self.path.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            for img_path in class_dir.rglob("*"):
                if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    samples.setdefault(class_name, []).append(str(img_path.resolve()))

        index_file.write_text(json.dumps(samples))
        return samples
    
    def _get_samples_from_s3(self):
        s3_client = boto3.client('s3')
        s3_bucket = S3Url(self.path).bucket
        s3_prefix = S3Url(self.path).key
        index_key = f"{s3_prefix}samples.json"

        try:
            obj = s3_client.get_object(Bucket=s3_bucket, Key=index_key)
            return json.loads(obj['Body'].read().decode('utf-8'))
        except Exception as e:
            # logger.warning(f"Falling back to full scan for data location: {e}")
            pass

        samples = {}
        paginator = s3_client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=s3_bucket, Prefix=s3_prefix):
            for blob in page.get('Contents', []):
                key = blob['Key']
                if key.lower().endswith(('.jpg', '.jpeg', '.png')):
                    class_name = key[len(s3_prefix):].lstrip('/').split('/')[0]
                    samples.setdefault(class_name, []).append(key)

        s3_client.put_object(Bucket=s3_bucket, Key=index_key, Body=json.dumps(samples).encode('utf-8'))
        return samples
    
    @functools.cached_property
    def _classed_items(self):
        return [(blob, class_idx)
                for class_idx, class_name in enumerate(self.samples)
                for blob in self.samples[class_name]]

    def get_samples(self, indices: List[int]):
        return [self._classed_items[i] for i in indices]

    def __len__(self):
        return len(self._classed_items)


    def _create_partitions(self):
        partitions = [[] for _ in range(self.num_partitions)]
        current_partition = 0
        total_items = len(self._classed_items)
         # Calculate the base partition size such that it is divisible by batch_size
        base_partition_size = (total_items // self.num_partitions) // self.batch_size * self.batch_size

        for idx, sample in enumerate(self._classed_items):
            #add to partions list in round robin fashion
            if len(partitions[current_partition]) >= base_partition_size:
                partitions[self.num_partitions - 1].append(idx)  # Add to the last partition if the current one is full
            else:
                partitions[current_partition].append(idx)
            current_partition = (current_partition + 1) % self.num_partitions

        return partitions
