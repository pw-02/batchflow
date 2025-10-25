import os
import sys
import time
import json
import socket
import logging
from uuid import uuid4
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
from abc import ABC, abstractmethod

import grpc
import hydra
import lz4.frame
import redis
import boto3
from botocore.config import Config
from omegaconf import DictConfig
import torch
import torchvision.transforms as T
from PIL import Image

from batchflow.protos import batchflow_pb2 as mbaas_pb2
from batchflow.protos import batchflow_pb2_grpc as mbaas_pb2_grpc
from multiprocessing import Process


config = Config(
    max_pool_connections=500  # adjust based on concurrency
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
            print(f"Falling back to full scan for data location: {e}")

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
        
        with ThreadPoolExecutor() as executor:
            batch_samples = list(executor.map(lambda s: load_object(s[0], s[1]), samples))

        return batch_samples


def get_ip():
    # Gets the primary IP address (not always public)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Doesn't need to be reachable
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = f"127.0.0.1_{uuid4().hex[:8]}"  # Fallback to localhost with a unique suffix
    finally:
        s.close()
    return ip

class BatchProducerWorker:
    def __init__(self, cfg: DictConfig, logger=None, worker_id: Optional[str] = None, s3_bucket: Optional[str] = None):
        self.worker_id  = get_ip() if worker_id is None else worker_id   # or f"worker-{get_ip()}"
        self.cfg = cfg
        self.target = f"{cfg.grpc_host}:{cfg.grpc_port}"
        self.channel = None
        self.stub = None
        self.logger: logging.Logger = logger
        self.cache = None
        self.cache_host = None
        self.cache_port = None
        self.s3_loader = None
        self.dataset_path = None
        self.use_compression = False
        self.s3_bucket = s3_bucket
        pass

    def connect(self):
        if self.channel:
            self.channel.close()
        self.channel = grpc.insecure_channel(self.target,options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),    # 64 MiB
            ("grpc.max_receive_message_length", 64 * 1024 * 1024), # 64 MiB
        ])
        self.stub = mbaas_pb2_grpc.BatchFlowServiceStub(self.channel)
        self.logger.info(f"Connected to coordinator at {self.target}")
    
    def safe_grpc_call(self, call_fn, action="gRPC call", max_retries=2):
        for attempt in range(1, max_retries+1):
            try:
                return call_fn()
            except grpc.RpcError as e:
                self.logger.error(f"{action} failed (attempt {attempt}): {e} (code={e.code()})")
                self.reconnect_if_needed()
                if attempt == max_retries:
                    raise
            except Exception as e:
                self.logger.error(f"{action} encountered an exception: {e}", exc_info=True)
                if attempt == max_retries:
                    raise
    
    def reconnect_if_needed(self):
        self.logger.info("Attempting to reconnect gRPC channel...")
        self.connect()
        time.sleep(5)

    def deserialize(self, data: bytes) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decompress and load a batch from bytes."""
        data = self.decompress(data)
        with BytesIO(data) as buffer:
            return torch.load(buffer)

    def serialize(self, inputs: torch.Tensor, labels: torch.Tensor) -> bytes:
        """Serialize and compress a batch for cache storage."""
        with BytesIO() as buffer:
            torch.save((inputs, labels), buffer)
            return self.compress(buffer.getvalue())
    
    def decompress(self, data: bytes) -> bytes:
        return lz4.frame.decompress(data) if self.use_compression else data

    def compress(self, data: bytes) -> bytes:
        return lz4.frame.compress(data) if self.use_compression else data

    def build_transforms_from_dict(self, config: Dict[str, Any]) -> T.Compose:
        transforms_list = []
        # resize
        if "resize" in config:
            size = config["resize"]
            transforms_list.append(T.Resize(size))

        # # crop
        # if "crop" in config:
        #     size = config["crop"]
        #     transforms_list.append(T.CenterCrop(size))

        # augmentations
        for aug in config.get("augmentations", []):
            if isinstance(aug, str):  # e.g. "RandomHorizontalFlip"
                aug_name, aug_args = aug, {}
            elif isinstance(aug, dict):  # e.g. {"ColorJitter": {...}}
                aug_name, aug_args = next(iter(aug.items()))
            else:
                raise ValueError(f"Unsupported augmentation format: {aug}")

            if not hasattr(T, aug_name):
                raise ValueError(f"Unsupported augmentation: {aug_name}")
            transform_cls = getattr(T, aug_name)
            transforms_list.append(transform_cls(**aug_args))

        # always ToTensor before Normalize
        transforms_list.append(T.ToTensor())

        # normalize
        if "normalize" in config:
            norm = config["normalize"]
            transforms_list.append(T.Normalize(mean=norm["mean"], std=norm["std"]))

        return T.Compose(transforms_list)\
        
    def check_cached_batch(self, batch_key: str) -> Optional[bytes]:
          return self.cache.exists(batch_key) > 0

    def set_cached_batch(self, batch_key: str, data: bytes, max_retries: int = 1) -> bool:
        """Try to cache a batch. If cache is full, request eviction via gRPC."""
        attempt = 0
        evicted_batch_id = None

        while attempt <= max_retries:
            try:
                self.cache.set(batch_key, data)
                return True  # success
            except Exception as e:
                err_str = str(e).lower()
                self.logger.warning(f"[Attempt {attempt}] Cache insert failed for {batch_key}: {e}")

                if "oom" in err_str or "memory" in err_str:
                    # Ask coordinator for eviction
                    req = mbaas_pb2.EvictBatchRequest(batch_id=batch_key)
                    resp = self.safe_grpc_call(
                        lambda: self.stub.RequestEviction(req),
                        action="RequestEviction",
                        max_retries=2,
                    )

                    if resp and resp.did_evict_batch:
                        evicted_batch_id = resp.evicted_batch_id
                        self.logger.info(
                            f"Coordinator evicted {evicted_batch_id} to make space for {batch_key}"
                        )
                        attempt += 1
                        continue  # retry the insert
                    else:
                        msg = resp.message if resp else "no response"
                        self.logger.warning(f"Eviction denied/failed for {batch_key}: {msg}")
                        return False
                else:
                    # Some other error, not OOM
                    self.logger.error(f"Non-eviction error inserting {batch_key}: {e}")
                    return False
                
        # If loop exits without success
        self.logger.error(f"Failed to cache batch {batch_key} after {max_retries} retries.")
        return False

    
    def apply_transform(self, pair, transform):
        img, label = pair
        return transform(img), label
    
    def sent_worker_result(self,batch_id, is_cached, s3_key=None):
        def _call():
            req = mbaas_pb2.NotifyBatchIsCachedRequest(batch_id=batch_id, is_cached=is_cached, s3_key=s3_key)
            self.stub.NotifyBatchIsCached(req)
        try:
            self.safe_grpc_call(_call, action=f"NotifyBatchIsCachedRequest", max_retries=3)
        except grpc.RpcError as e:
            self.logger.error(f"gRPC error sending NotifyBatchIsCachedRequest after retries: {e} (code={e.code()})")


    def fetch_and_run_task(self):
        try:
            # --- 1. Pull a new job from the dispatcher ---
            try:
                response = self.stub.WorkerRequestBatch(mbaas_pb2.WorkerRequestBatchRequest(worker_id=self.worker_id))
            except grpc.RpcError as e:
                self.logger.error(f"gRPC error while fetching subjob: {e} (code={e.code()})")
                self.reconnect_if_needed()
                return
            
            if not response.batch_available:
                self.logger.info("No work available. Sleeping...")
                time.sleep(1)
                return
            
            batch_id = response.batch.batch_id
            samples=  json.loads(response.batch.samples)
            pipeline_json = response.pipeline_json
            use_compression = response.use_compression
            dataset_path = response.dataset_path
            cache_host = response.cache_host
            cache_port = response.cache_port

            self.logger.info(f"Prefteching batch {batch_id} with {len(samples)} samples.")

            if self.cache_host != cache_host or self.cache_port != cache_port:
                self.cache_host = cache_host
                self.cache_port = cache_port
                self.cache = redis.StrictRedis(host=cache_host, port=cache_port)
            
            if self.dataset_path != dataset_path:
                self.dataset_path = dataset_path
                self.s3_loader = ImageFolderS3Loader(dataset_path, num_workers=None)

            if self.use_compression != use_compression:
                self.use_compression = use_compression

            #check if batch is already cached:
            batch_is_cached = self.check_cached_batch(batch_id)

            if batch_is_cached:
                self.logger.info(f"Batch {batch_id} is already cached.")
                self.sent_worker_result(batch_id, is_cached=True)
                return

            pipeline_cfg = json.loads(pipeline_json) if isinstance(pipeline_json, str) else pipeline_json
            transforms = self.build_transforms_from_dict(pipeline_cfg)

            batch_samples = self.s3_loader.load_samples(samples)
            
            with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
                results = list(executor.map(lambda p: self.apply_transform(p, transforms), batch_samples))

            batch_inputs, batch_labels = zip(*results)
            batch_inputs = torch.stack(batch_inputs)
            batch_labels = torch.tensor(batch_labels, dtype=torch.long)
            serialized_batch = self.serialize(batch_inputs, batch_labels)
            batch_is_cached = self.set_cached_batch(batch_id, serialized_batch)

            #upload to s3 bucket if specified
            if self.s3_bucket is not None:
                s3 = boto3.client("s3", config=config)
                s3_key = f"{self.s3_bucket}/{batch_id}.pt.lz4" if self.use_compression else f"{self.s3_bucket}/{batch_id}.pt"
                try:
                    s3.put_object(Bucket=self.s3_bucket, Key=s3_key, Body=serialized_batch)
                    self.logger.info(f"Uploaded batch {batch_id} to S3 at {s3_key}")
                except Exception as e:
                    self.logger.error(f"Failed to upload batch {batch_id} to S3: {e}", exc_info=True)

            self.sent_worker_result(batch_id, batch_is_cached , s3_key)

        except Exception as e:
            self.logger.error(f"Error during worker batch processing: {e}", exc_info=True)
            self.sent_worker_result(
                batch_id,
                is_cached=False,
                s3_key=None
            )

    def run(self):
        self.connect()
        while True:
            self.fetch_and_run_task()


@hydra.main(config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("worker.log")
        ]
    )

    logger = logging.getLogger("worker")
    num_workers = cfg.get("num_prefetch_workers", None)  # add this to config
    if num_workers is None or num_workers < 1:
        raise ValueError("num_prefetch_workers must be set to a positive integer in the config.")
    procs = []
    for i in range(num_workers):
        p = Process(target=run_worker, args=(cfg, i))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()


def run_worker(cfg: DictConfig, worker_idx: int):
    logger = logging.getLogger(f"worker-{worker_idx}")
    worker = BatchProducerWorker(cfg, logger, worker_id=f"worker-{worker_idx}")
    worker.run()



# @hydra.main(config_path="../conf", config_name="config")
# def main(cfg: DictConfig):
#     logging.basicConfig(
#         level=logging.INFO,
#         format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
#         handlers=[
#             logging.StreamHandler(sys.stdout),
#             logging.FileHandler("worker.log")
#         ]
#     )

#     logger = logging.getLogger("worker")
#     logger.info("Starting ZKProofWorker...")

#     worker = BatchProducerWorker(cfg, logger)
#     worker.run()



if __name__ == "__main__":
     main()