from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from typing import Any, Dict, List, Tuple, Union
import boto3
import redis
from PIL import Image
import torch
import torchvision.transforms as transforms
import lz4.frame
import botocore.config
import time
import torchvision.transforms as T
import io


# Create the S3 client with the custom config
s3_client = boto3.client('s3', config=botocore.config.Config( max_pool_connections=500))
redis_client = None

# ------------------- Serializer -------------------
class Serializer:
    """Handles compression and serialization of torch tensors."""

    # def __init__(self, tensor_format: str = "torch"):
    #     self.tensor_format = tensor_format
    @staticmethod
    def dump(inputs: torch.Tensor, labels: torch.Tensor, use_compression: bool) -> bytes:
        with io.BytesIO() as buf:
            torch.save((inputs, labels), buf)
            data = buf.getvalue()
        return lz4.frame.compress(data) if use_compression else data
    
    @staticmethod
    def load(stream: bytes, use_compression: bool = True):
        if use_compression:
            stream = lz4.frame.decompress(stream)
        with io.BytesIO(stream) as buf:
            return torch.load(buf, map_location="cpu")


# ------------------- Transform Registry -------------------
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
   

def load_samples(s3_client, s3_bucket, samples: List[Tuple[str, int]]) -> List[Tuple[Image.Image, int]]:

    def load_object(path: str, label: int):
        try:
            obj = s3_client.get_object(Bucket=s3_bucket, Key=path)
            return Image.open(io.BytesIO(obj["Body"].read())).convert("RGB"), label
        except Exception as e:
            # self.logger.warning(f"[FETCH FAIL] {path}: {e}")
            # return Image.new("RGB", (224, 224)), label  # fallback dummy
            print(f"[FETCH FAIL] {path}: {e}")

    with ThreadPoolExecutor() as executor:
        return list(executor.map(lambda s: load_object(s[0], s[1]), samples))

def build_batch(
        batch_id: str,
        samples: List[Tuple[str, int]],
        transform_pipeline,
        s3_client, 
        s3_bucket,
        # dataset_prefix: str,
        use_compression: bool,
        use_dummy: bool = False):

    try:
        start_time = time.perf_counter()
        # samples = parse_samples(samples)
        if use_dummy:
            batch_size = len(samples) if samples else 4
            inputs = torch.randn(batch_size, 3, 224, 224)
            labels = torch.randint(0, 10, (batch_size,))
            return inputs, labels
        
        pipeline_cfg = (json.loads(transform_pipeline)if isinstance(transform_pipeline, str)else transform_pipeline)
        transform = TransformRegistry.build(pipeline_cfg)

        batch_samples = load_samples(s3_client, s3_bucket, samples)

        with ThreadPoolExecutor() as executor:
            results = list(executor.map(lambda p: (transform(p[0]), p[1]), batch_samples))
        
        batch_inputs, batch_labels = zip(*results)
        batch_inputs = torch.stack(batch_inputs)
        batch_labels = torch.tensor(batch_labels, dtype=torch.long)
        blob = Serializer.dump(batch_inputs, batch_labels, use_compression)
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)

        return (batch_id, blob, elapsed_ms, True)   # True = success
    
    except Exception as e:
        return (batch_id, b"", elapsed_ms, False)


def bytes_to_mb(byte_data):
    size_in_bytes = len(byte_data)  # Get size in bytes
    size_in_mb = size_in_bytes / (1024 * 1024)  # Convert to megabytes
    return size_in_mb

def parse_samples(sample_msgs) -> List[tuple]:
    """Convert proto Sample messages -> list of (uri, int(label))."""
    parsed = []
    for s in sample_msgs:
        try:
            parsed.append((s.uri, int(s.label)))
        except ValueError:
            parsed.append((s.uri, -1))  # fallback
    return parsed

def _try_cache_batch_redis(batch_key: str, data: bytes, max_retries: int = 1) -> bool:
        """ Try to cache a batch in Redis. If cache is full, request eviction via gRPC.
        Retries eviction+insert cycle up to max_retries times.
        """
        for attempt in range(max_retries + 1):  # total attempts = max_retries + 1
            try:
                redis_client.set(batch_key, data)
                return True
            except Exception as e:
                err_str = str(e).lower()
                if "oom" in err_str or "memory" in err_str:
                    # resp = self.send_eviction_request(batch_key)
                    # if resp and getattr(resp, "did_evict_batch", False):
                    # #     continue  # retry insert
                    # else:
                    #     msg = getattr(resp, "message", "no response")
                    #     self.logger.warning(f"Eviction denied/failed for {batch_key}: {msg}")
                    #     return False
                    return False  #
                else:
                    # self.logger.error(f"Non-eviction error inserting {batch_key}: {e}", exc_info=True)
                    return False
        # If loop exits without success
        # self.logger.error(f"Failed to cache batch {batch_key} after {max_retries + 1} attempts.")
        return False


def lambda_handler(event, context):
    try:
        global s3_client
        global redis_client

        task = event.get('task')

        if task == 'warmup':
            return {'success': True, 'message': 'function warmed'}
        
        batch_id = event.get('batch_id')
        bucket_name = event.get('bucket_name')
        transform_pipeline = event.get('transform_pipeline')
        dataset_prefix = event.get('dataset_prefix')
        use_compression = event.get('use_compression', True)
        batch_samples = parse_samples(event.get('batch_samples', []))
        cache_host, cache_port = event.get('cache_address').split(':')

        if redis_client is None:
            redis_client = redis.StrictRedis(host=cache_host, port=int(cache_port))

        if redis_client.exists(batch_id) > 0:
            return {
            'success': True,
            'is_cached': True,
            'message': f"Successfully cached '{batch_id}'"
            }

        batch_id, blob, elapsed_ms, success = build_batch(
                    batch_id,
                    batch_samples,
                    transform_pipeline,
                    s3_client,
                    bucket_name,
                    # dataset_prefix,
                    use_compression,
                    use_dummy=False
                )
        is_cached, status = _try_cache_batch_redis(batch_id, blob)
        
        return {
            'success': True,
            'is_cached': True,
            'message': f"Successfully cached '{batch_id}'"
            }
    except Exception as e:
        return {
            'success': False,
            'message': str(e)
        }

if __name__ == '__main__':
    # Define the data dictionary with detailed formatting

    data = {
        "bucket_name": "imagenet1k-sdl",
        "batch_id": 1,
        "batch_samples": [
            ["train/n01440764/n01440764_10026.JPEG", 0],
            ["train/n01440764/n01440764_10026.JPEG", 0],
            ["train/n01440764/n01440764_10026.JPEG", 0],
        ],
        "cache_address": "54.184.21.219:6378",
        "task": "build_batch",
        "transform_pipeline": None
    }

    json_data = json.dumps(data)

    # Call the lambda_handler function with the defined data
    lambda_handler(json_data, None)
