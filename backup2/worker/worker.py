import os
import sys
import time
import threading
import logging
import json
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Optional
from uuid import uuid4
from io import BytesIO
from urllib.parse import urlparse
from disdl.utils.utils import setup_logger

import grpc
import redis
import boto3
import torch
from PIL import Image
import torchvision.transforms as T
import lz4.frame
import hydra
from omegaconf import DictConfig

from disdl.protos import batchservice_pb2 as pb, batchservice_pb2_grpc as pb_grpc

# Helper for S3 URLs
class S3Url:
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

class BatchWorker:
    def __init__(self, cfg: DictConfig, logger: logging.Logger):
        self.worker_id = str(uuid4())
        self.cfg = cfg
        self.logger = logger

        # Setup manager/dispatcher connection info
        self.manager_addr = f"localhost:50051"
        self.channel = None
        self.stub = None

        self.use_compression = True
        self.redis_client = None
        self.s3_client = None

        # State
        self.state = "idle"

    # --- Connection Methods ---
    def connect(self):
        if self.channel:
            self.channel.close()
        self.channel = grpc.insecure_channel(self.manager_addr)
        self.stub = pb_grpc.BatchServiceStub(self.channel)
        self.logger.info(f"Connected to manager at {self.manager_addr}")

    # --- Cache Client Init ---
    def _initialize_redis(self):
        if self.redis_client is None:
            self.redis_client = redis.StrictRedis(
                host=self.redis_host,
                port=self.redis_port,
                decode_responses=False
            )

    def _initialize_s3(self):
        if self.s3_client is None:
            self.s3_client = boto3.client("s3")

    # --- Heartbeat Thread ---
    def heartbeat_thread(self):
        while True:
            try:
                self.stub.Heartbeat(pb.WorkerHeartbeat(
                    worker_id=self.worker_id,
                    status=self.state,
                    batch_id=""
                ))
            except Exception as e:
                self.logger.warning(f"Heartbeat failed: {e}")
            time.sleep(10)

    # --- Build and Transform Batch ---
    def build_batch(self, samples: List[Tuple[str, int]], transform: Optional[T.Compose], s3_bucket: Optional[str] = None, use_local_folder=False):
        self.logger.info(f"Loading {len(samples)} samples...")

        def load_image(path):
            if use_local_folder:
                with open(path, 'rb') as f:
                    return Image.open(f).convert("RGB")
            else:
                self._initialize_s3()
                obj = self.s3_client.get_object(Bucket=s3_bucket, Key=path)
                return Image.open(BytesIO(obj["Body"].read())).convert("RGB")

        with ThreadPoolExecutor() as executor:
            images = list(executor.map(lambda s: load_image(s[0]), samples))

        batch_data, batch_labels = [], []
        for img, (_, label) in zip(images, samples):
            img_out = transform(img) if transform else img
            batch_data.append(img_out)
            batch_labels.append(label)
        return batch_data, batch_labels

    # --- Batch Uploading ---
    def upload_batch(self, batch_id: str, batch_data: List[torch.Tensor], batch_labels: List[int], redis_url: str) -> str:
        # Serialize batch
        data_tensor = torch.stack(batch_data)
        labels_tensor = torch.tensor(batch_labels, dtype=torch.long)

        with BytesIO() as buffer:
            torch.save((data_tensor, labels_tensor), buffer)
            raw_bytes = buffer.getvalue()

        if self.use_compression:
            raw_bytes = lz4.frame.compress(raw_bytes)

        # Try Redis first
        location = None

        if redis_url:
            parsed_url = urlparse(redis_url)
            self.redis_host = parsed_url.hostname
            self.redis_port = parsed_url.port or 6379
            self._initialize_redis()
            try:
                self.redis_client.set(batch_id, raw_bytes)
                location = f"redis://{self.redis_host}:{self.redis_port}/{batch_id}"
                self.logger.info(f"Batch {batch_id} cached in Redis.")
                return location
            except Exception as e:
                self.logger.warning(f"Redis caching failed for {batch_id}: {e}")

        # Fallback to S3
        if self.s3_bucket:
            self._initialize_s3()
            s3_key = f"batches/{batch_id}.pt"
            try:
                self.s3_client.upload_fileobj(BytesIO(raw_bytes), self.s3_bucket, s3_key)
                location = f"s3://{self.s3_bucket}/{s3_key}"
                self.logger.info(f"Batch {batch_id} uploaded to S3 at {location}")
                return location
            except Exception as e:
                self.logger.error(f"Failed to upload batch {batch_id} to S3: {e}")

        raise RuntimeError(f"Batch {batch_id} could not be cached in Redis or S3.")
    

    def build_transform(self, transform_json):
        """
        Build a torchvision.transforms.Compose pipeline from a JSON string config.

        Args:
            transform_json (str): JSON string describing the pipeline (keys: resize, normalize, augmentations).

        Returns:
            torchvision.transforms.Compose: The transform pipeline.
        """
        config = json.loads(transform_json)
        steps = []

        # Resize
        if "resize" in config:
            steps.append(T.Resize(tuple(config["resize"])))

        # Augmentations (in the order listed)
        for aug in config.get("augmentations", []):
            if aug == "RandomHorizontalFlip":
                steps.append(T.RandomHorizontalFlip())
            elif aug == "RandomCrop":
                # You may want to specify padding, or just crop to the resize shape
                size = tuple(config["resize"]) if "resize" in config else (32, 32)
                steps.append(T.RandomCrop(size))
            # Add more augmentations here as needed
            # elif aug == "ColorJitter":
            #     steps.append(T.ColorJitter(...))

        # Always convert to tensor before normalization
        steps.append(T.ToTensor())

        # Normalize
        if "normalize" in config:
            norm = config["normalize"]
            steps.append(T.Normalize(mean=norm["mean"], std=norm["std"]))

        return T.Compose(steps)


    # --- Batch Status Reporting ---
    def report_ready(self, batch_id: str, location: str):
        try:
            self.stub.NotifyBatchReady(pb.NotifyBatchReadyRequest(
                batch_id=batch_id,
                location=location,
            ))
            self.state = "idle"
        except Exception as e:
            self.logger.error(f"Failed to report ready for {batch_id}: {e}")

    def report_failure(self, batch_id: str, message: str):
        try:
            self.stub.ReportBatchReady(pb.ReportBatchReadyRequest(
                worker_id=self.worker_id,
                batch_id=batch_id,
                status="failed",
                message=message
            ))
        except Exception as e:
            self.logger.error(f"Failed to report failure for {batch_id}: {e}")

    # --- Main Worker Loop ---
    def run(self):
        self.connect()
        # threading.Thread(target=self.heartbeat_thread, daemon=True).start()
        while True:
            try:
                # 1. Ask for batch assignment
                work_request = pb.BatchWorkRequest(worker_id=self.worker_id)
                batch_assignment = self.stub.AssignBatchWork(work_request)
                if not batch_assignment.assigned:
                    self.logger.info("No batch assigned; sleeping...")
                    self.state = "idle"
                    time.sleep(5)
                    continue

                self.state = "working"
                batch_id = batch_assignment.batch_id
                samples = json.loads(batch_assignment.samples)
                s3_cache_bucket = batch_assignment.s3_cache_bucket
                transform = self.build_transform(batch_assignment.transforms)
                self.logger.info(f"Processing batch: {batch_id}")
                redis_url = batch_assignment.redis_cache_url

                try:
                    batch_data, batch_labels = self.build_batch(samples, transform, s3_cache_bucket)
                    location = self.upload_batch(batch_id, batch_data, batch_labels, redis_url)
                    self.report_ready(batch_id, location)
                    self.logger.info(f"✅ Batch {batch_id} built and uploaded to {location}")
                except Exception as e:
                    self.logger.error(f"Error processing batch {batch_id}: {e}", exc_info=True)
                    self.report_failure(batch_id, str(e))
                finally:
                    self.state = "idle"
                    time.sleep(2)
            except grpc.RpcError as e:
                self.logger.error(f"❌ gRPC error: {e.details()} (code={e.code()})")
                self.state = "error"
                self.connect()
                time.sleep(5)
            except Exception as e:
                self.logger.error(f"❌ Worker error: {e}", exc_info=True)
                self.state = "error"
                time.sleep(5)

# --- Hydra Entrypoint ---
@hydra.main(config_path="../conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    logger = setup_logger(name="disdl", log_file="disdl.log")
    logger.info("Starting BatchWorker...")
    worker = BatchWorker(cfg, logger)
    worker.run()

if __name__ == "__main__":
    main()
