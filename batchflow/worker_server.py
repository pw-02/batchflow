import json
import logging
import os
import time
import io
from typing import Any, Dict, List, Tuple

import grpc
from concurrent import futures
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor

import torch
import torchvision.transforms as T
from PIL import Image
import lz4.frame
import redis
import boto3
from botocore.config import Config

from batchflow.protos import worker_pb2, worker_pb2_grpc
from batchflow.core.s3helper import ImageFolderS3Loader

# ------------------- Logging -------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("worker_service")


class TransformRegistry:
    """Safe registry for torchvision transforms."""
    REGISTRY = {
        "Resize": T.Resize,
        "RandomCrop": T.RandomCrop,
        "ColorJitter": T.ColorJitter,
        "RandomHorizontalFlip": T.RandomHorizontalFlip,
        "RandomVerticalFlip": T.RandomVerticalFlip,
        "CenterCrop": T.CenterCrop,
        "Grayscale": T.Grayscale,
    }

    @classmethod
    def build(cls, config: Dict[str, Any]) -> T.Compose:
        transforms_list = []

        if "resize" in config:
            transforms_list.append(T.Resize(config["resize"]))

        for aug in config.get("augmentations", []):
            if isinstance(aug, str):
                aug_name, aug_args = aug, {}
            elif isinstance(aug, dict):
                aug_name, aug_args = next(iter(aug.items()))
            else:
                raise ValueError(f"Unsupported augmentation format: {aug}")

            if aug_name not in cls.REGISTRY:
                raise ValueError(f"Unsupported augmentation: {aug_name}")
            transforms_list.append(cls.REGISTRY[aug_name](**aug_args))

        transforms_list.append(T.ToTensor())

        if "normalize" in config:
            norm = config["normalize"]
            transforms_list.append(T.Normalize(mean=norm["mean"], std=norm["std"]))

        return T.Compose(transforms_list)
    
class BatchBuilder:
    """Handles dataset loading, transformation, and batch creation."""

    @staticmethod
    def build(
        batch_id: str,
        samples: List[Tuple[str, int]],
        transform_pipeline,
        dataset_prefix: str,
        use_dummy: bool = False,
    ):
        if use_dummy:
            batch_size = len(samples) if samples else 4
            inputs = torch.randn(batch_size, 3, 224, 224)  # dummy images
            labels = torch.randint(0, 10, (batch_size,))
            return inputs, labels

        pipeline_cfg = (
            json.loads(transform_pipeline)
            if isinstance(transform_pipeline, str)
            else transform_pipeline
        )

        transforms = TransformRegistry.build(pipeline_cfg)

        loader = ImageFolderS3Loader(
            dataset_location=dataset_prefix,
            use_local_folder=False,
            num_workers=4,
        )
        batch_samples = loader.load_samples(samples)

        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
            results = list(executor.map(lambda p: (transforms(p[0]), p[1]), batch_samples))

        batch_inputs, batch_labels = zip(*results)
        return torch.stack(batch_inputs), torch.tensor(batch_labels, dtype=torch.long)

class Serializer:
    """Handles compression and serialization of torch tensors."""

    def __init__(self, compression="lz4"):
        self.compression = compression

    def dump(self, inputs: torch.Tensor, labels: torch.Tensor) -> bytes:
        with io.BytesIO() as buf:
            torch.save((inputs, labels), buf)
            data = buf.getvalue()
        return lz4.frame.compress(data) if self.compression == "lz4" else data

    def load(self, blob: bytes):
        if self.compression == "lz4":
            blob = lz4.frame.decompress(blob)
        with io.BytesIO(blob) as buf:
            return torch.load(buf, map_location="cpu")

def parse_samples(sample_msgs) -> List[tuple]:
    """Convert proto Sample messages -> list of (uri, int(label))."""
    parsed = []
    for s in sample_msgs:
        try:
            parsed.append((s.uri, int(s.label)))
        except ValueError:
            parsed.append((s.uri, -1))  # fallback
    return parsed


class WorkerService(worker_pb2_grpc.WorkerServiceServicer):
    def __init__(self, num_subprocs=4, redis_url="redis://localhost:6379/0", s3_config=None, logger=None):
        self.executor = futures.ProcessPoolExecutor(max_workers=num_subprocs)
        self.cache = redis.StrictRedis.from_url(redis_url)
        self.logger = logger or logging.getLogger("worker_service")
        self.serializer = Serializer("lz4")
        self.s3_config = s3_config or Config(max_pool_connections=500)

    def _get_or_build_batch(self, request, allow_cache=True):
        cache_key = f"{request.dataset_prefix}:{request.batch.batch_id}"
        blob = self.cache.get(cache_key) if allow_cache else None

        if blob:
            return blob

        samples = parse_samples(request.batch.samples)
        inputs, labels = self.executor.submit(
            BatchBuilder.build,
            request.batch.batch_id,
            samples,
            request.batch.transform_pipeline,
            request.dataset_prefix,
            request.dataset_prefix == "dummy-dataset",
        ).result()

        blob = self.serializer.dump(inputs, labels)
        self.cache.set(cache_key, blob)
        return blob

    def BuildAndCache(self, request, context):
        self.logger.info(f"[Worker] BuildAndCache for batch {request.batch.batch_id}")
        start_time = time.time()

        try:
            self._get_or_build_batch(request, allow_cache=True)
            build_time_ms = int((time.time() - start_time) * 1000)
            return worker_pb2.BuildBatchResponse(
                batch_id=request.batch.batch_id,
                cache_status=worker_pb2.CACHED,
                success=True,
                error_message="",
                build_time_ms=build_time_ms,
            )
        except Exception as e:
            self.logger.error("BuildAndCache failed", exc_info=True)
            return worker_pb2.BuildBatchResponse(
                batch_id=request.batch.batch_id,
                cache_status=worker_pb2.NOT_CACHED,
                success=False,
                error_message=str(e),
                build_time_ms=0,
            )

    def StreamBatch(self, request, context):
        self.logger.info(f"[Worker] StreamBatch for batch {request.batch.batch_id}")
        try:
            blob = self._get_or_build_batch(request, allow_cache=True)
            chunk_size = 4 * 1024 * 1024  # 4MB
            for i in range(0, len(blob), chunk_size):
                yield worker_pb2.BatchData(
                    tensor_chunk=blob[i: i + chunk_size],
                    chunk_index=i // chunk_size,
                    last_chunk=(i + chunk_size >= len(blob)),
                    compression="lz4" if i == 0 else "",
                )
        except Exception as e:
            self.logger.error("StreamBatch failed", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return


def serve(port=50051, num_subprocs=4):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    worker_pb2_grpc.add_WorkerServiceServicer_to_server(
        WorkerService(num_subprocs=num_subprocs), server
    )
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    logger.info(f"[Worker] Service listening on port {port}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve(port=50052, num_subprocs=2)
