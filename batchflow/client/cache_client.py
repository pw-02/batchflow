# batchflow/client/cache_utils.py
import logging
import os
import io
import redis
import torch
import lz4.frame
import tempfile
import time

class CacheClient:
    """Client-side cache interface supporting Redis and disk backends."""
    def __init__(
        self,
        mode="redis",
        redis_host="localhost",
        redis_port=6379,
        cache_dir="/tmp/batchflow_cache",
        use_compression=False,
        logger: logging.Logger = None
    ):
        self.mode = mode
        self.use_compression = use_compression
        self.logger = logger or logging.getLogger(__name__)

        if mode == "redis":
            self.client = redis.Redis(host=redis_host, port=redis_port, decode_responses=False)
        elif mode == "disk":
            os.makedirs(cache_dir, exist_ok=True)
            self.cache_dir = cache_dir
        else:
            raise ValueError(f"Unsupported cache mode: {mode}")
        
    
    

    # ---------- Serialization ----------
    def _serialize(self, tensor_data) -> bytes:
        """
        Serializes and compresses a tensor batch for caching.
        Returns the compressed byte blob.
        """
        try:
            with io.BytesIO() as buffer:
                torch.save(tensor_data, buffer)
                blob = buffer.getvalue()
            compressed_blob = lz4.frame.compress(blob) if self.use_compression else blob
            return compressed_blob
        except Exception as e:
            self.logger.error(f"[Cache] ❌ Failed to serialize tensor for caching: {e}")
            return None
        
    def _deserialize(self, data: bytes):
        """
        Decompresses and deserializes a cached batch of tensors.
        Returns the loaded tensor or raises an error.
        """
        if data is None:
            raise ValueError("No cached data provided for deserialization")
        try:
            blob = lz4.frame.decompress(data) if self.use_compression else data
            with io.BytesIO(blob) as buffer:
                return torch.load(buffer, map_location="cpu")
        except Exception as e:
            self.logger.error(f"[Cache] ❌ Failed to deserialize cached tensor: {e}")
            return None
    
    # ---------- Unified ----------
    def get(self, batch_id):
        """
        Retrieves a batch from cache.
        Returns the tensor if found, else None.
        """
        return self.get_from_redis(batch_id) if self.mode == "redis" else self.get_from_disk(batch_id)
    
    def put(self, batch_id, tensor_data):
        """
        Stores a tensor batch into cache.
        """
        return self.put_to_redis(batch_id, tensor_data) if self.mode == "redis" else self.put_to_disk(batch_id, tensor_data)


    # # ---------- Redis ----------
    # def _redis_key(self, batch_id):
    #     return f"batch:{batch_id}"

    def get_from_redis(self, batch_id):
        try:
            start_time = time.perf_counter()
            cached_data = self.client.get(batch_id)
            fetch_time = time.perf_counter() - start_time
            if cached_data:
                start_time = time.perf_counter()
                tensor = self._deserialize(cached_data)
                deserialize_time = time.perf_counter() - start_time
                if tensor is not None:
                    self.logger.debug(f"[Cache] ✅ Cache hit for batch {batch_id}")
                    return tensor, fetch_time, deserialize_time
            # self.logger.debug(f"[Cache] ❌ Cache miss for batch {batch_id}")
            return None
        except Exception as e:
            self.logger.error(f"[Cache] ❌ Error accessing cache for batch {batch_id}: {e}")
            return None
        

    def put_to_redis(self, batch_id, tensor_data):
        """
        Serializes and stores a tensor batch into cache.
        """
        did_cache = False
        try:
            
            blob = self._serialize(tensor_data)
            self.client.set(batch_id, blob)
            self.logger.debug(f"[Cache] ✅ Stored batch {batch_id} to cache")
            did_cache = True
        except Exception as e:
            self.logger.error(f"[Cache] ❌ Failed to store batch {batch_id} to cache: {e}")
            did_cache = False
        finally:
            return did_cache



    # ---------- Disk ----------
    def _disk_path(self, batch_id):
        return os.path.join(self.cache_dir, f"{batch_id}.pt")

    def get_from_disk(self, batch_id):
        path = self._disk_path(batch_id)
        start_time = time.perf_counter()
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    blob = f.read()
                tensor = self._deserialize(blob)
                total_time = time.perf_counter() - start_time
                return tensor, total_time, 0.0
            except Exception as e:
                self.logger.error(f"[CacheClient] Disk load failed for {path}: {e}")
        return None, 0.0, 0.0


    def put_to_disk(self, batch_id, tensor_data):
        path = self._disk_path(batch_id)
        tmp_path = tempfile.mktemp(suffix=".pt", dir=self.cache_dir)
        try:
            blob = self._serialize(tensor_data)
            with open(tmp_path, "wb") as f:
                f.write(blob)
            os.replace(tmp_path, path)
        except Exception as e:
            self.logger.error(f"[CacheClient] Disk save failed for {path}: {e}")
