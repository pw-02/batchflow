

from io import BytesIO
from typing import Tuple, Dict, Any, Optional
import torch
import lz4.frame
from torchvision import transforms as T


class BatchBuilder:
    def __init__(self, use_compression: bool = False):
        self.use_compression = use_compression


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
        

    # def set_cached_batch(self, batch_key: str, data: bytes, max_retries: int = 1) -> bool:
    #     """Try to cache a batch. If cache is full, request eviction via gRPC."""
    #     attempt = 0
    #     evicted_batch_id = None

    #     while attempt <= max_retries:
    #         try:
    #             self.cache.set(batch_key, data)
    #             return True  # success
    #         except Exception as e:
    #             err_str = str(e).lower()
    #             self.logger.warning(f"[Attempt {attempt}] Cache insert failed for {batch_key}: {e}")

    #             if "oom" in err_str or "memory" in err_str:
    #                 # Ask coordinator for eviction
    #                 req = mbaas_pb2.EvictBatchRequest(batch_id=batch_key)
    #                 resp = self.safe_grpc_call(
    #                     lambda: self.stub.RequestEviction(req),
    #                     action="RequestEviction",
    #                     max_retries=2,
    #                 )

    #                 if resp and resp.did_evict_batch:
    #                     evicted_batch_id = resp.evicted_batch_id
    #                     self.logger.info(
    #                         f"Coordinator evicted {evicted_batch_id} to make space for {batch_key}"
    #                     )
    #                     attempt += 1
    #                     continue  # retry the insert
    #                 else:
    #                     msg = resp.message if resp else "no response"
    #                     self.logger.warning(f"Eviction denied/failed for {batch_key}: {msg}")
    #                     return False
    #             else:
    #                 # Some other error, not OOM
    #                 self.logger.error(f"Non-eviction error inserting {batch_key}: {e}")
    #                 return False
                
    #     # If loop exits without success
    #     self.logger.error(f"Failed to cache batch {batch_key} after {max_retries} retries.")
    #     return False

    
    def apply_transform(self, pair, transform):
        img, label = pair
        return transform(img), label
    
    # def sent_worker_result(self,batch_id, is_cached):
    #     def _call():
    #         req = mbaas_pb2.NotifyBatchIsCachedRequest(batch_id=batch_id, is_cached=is_cached)
    #         self.stub.NotifyBatchIsCached(req)
    #     try:
    #         self.safe_grpc_call(_call, action=f"NotifyBatchIsCachedRequest", max_retries=3)
    #     except grpc.RpcError as e:
    #         self.logger.error(f"gRPC error sending NotifyBatchIsCachedRequest after retries: {e} (code={e.code()})")

    
