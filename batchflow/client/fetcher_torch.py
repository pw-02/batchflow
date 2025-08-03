from concurrent.futures import ThreadPoolExecutor
import time
import torch
from io import BytesIO
from batchflow.client.fetcher_base import BatchFetcherBase
import torchvision.transforms as T


class BatchFetcherTorch(BatchFetcherBase):
    def __init__(self, *args, transform=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.transform = self.build_transforms_from_dict(transform) if transform else (lambda x: x)

    def deserialize(self, data: bytes) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.decompress(data)
        with BytesIO(data) as buffer:
            return torch.load(buffer)

    def serialize(self, inputs: torch.Tensor, labels: torch.Tensor) -> bytes:
        with BytesIO() as buffer:
            torch.save((inputs, labels), buffer)
            return self.compress(buffer.getvalue())
        
    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label
    
    def build_transforms_from_dict(self, config: dict):
        transforms_list = []

        # Resize
        if "resize" in config:
            size = config["resize"]
            transforms_list.append(T.Resize(size))

        # Augmentations
        for aug in config.get("augmentations", []):
            if aug == "RandomHorizontalFlip":
                transforms_list.append(T.RandomHorizontalFlip())
            elif aug == "RandomCrop":
                crop_size = config.get("resize", [32, 32])  # default to resize size
                transforms_list.append(T.RandomCrop(crop_size))
            else:
                raise ValueError(f"Unsupported augmentation: {aug}")

        # ToTensor must come before Normalize
        transforms_list.append(T.ToTensor())

        # Normalize
        if "normalize" in config:
            norm = config["normalize"]
            transforms_list.append(T.Normalize(mean=norm["mean"], std=norm["std"]))

        return T.Compose(transforms_list)

    def fetch_batch(self) -> dict:
        iter_start = time.perf_counter()

        meta = self.request_batch_metadata()
        batch_id = meta["batch_id"]
        sample_list = meta["samples"]
        cache_on_miss =  meta["cache_on_miss"]
        is_cached = meta["is_cached"]
        eviction_candidate = meta["eviction_candidate"]
        
        grpc_overhead = time.perf_counter() - iter_start
        cache_hit = False
        fetch_time = transform_time = 0.0
        evicted_key = None
        batch_is_cached = False

        cached_batch = None
        if self.use_cache:
            fetch_start = time.perf_counter()
            cached_batch = self.get_cached_batch(batch_id)
            fetch_time = time.perf_counter() - fetch_start

        if cached_batch:
            cache_hit = True
            transform_start = time.perf_counter()
            batch_inputs, batch_labels = self.deserialize(cached_batch)
            transform_time = time.perf_counter() - transform_start
        else:
            fetch_start = time.perf_counter()
            batch_samples = self.s3_loader.load_samples(sample_list)
            fetch_time = time.perf_counter() - fetch_start

            batch_inputs = []
            batch_labels = []
            transform_start = time.perf_counter()
            with ThreadPoolExecutor() as executor:
                results = list(executor.map(self.apply_transform, batch_samples))
            batch_inputs, batch_labels = zip(*results)
            batch_inputs = torch.stack(batch_inputs)
            batch_labels = torch.tensor(batch_labels, dtype=torch.long)
            transform_time = time.perf_counter() - transform_start

            if cache_on_miss and self.use_cache:
                cache_start = time.perf_counter()
                serialized_batch = self.serialize(batch_inputs, batch_labels)
                batch_is_cached, evicted_key = self.set_cached_batch(batch_id, serialized_batch)
                transform_time += time.perf_counter() - cache_start

        return {
            "batch_id": batch_id,
            "inputs": batch_inputs,
            "labels": batch_labels,
            "cache_hit": cache_hit,
            "grpc_overhead": grpc_overhead,
            "fetch_time": fetch_time,
            "transform_time": transform_time,
            "batch_is_cached": batch_is_cached,
            "evicted_key": evicted_key,
            "total_time": time.perf_counter() - iter_start
        }
    

    
