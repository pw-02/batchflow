# batchflow/client/cache_utils.py
import pickle
import redis
import os
import torch


class CacheClient:
    """Client-side cache interface supporting Redis and disk backends."""
    def __init__(self, mode="redis", redis_host="localhost", redis_port=6379, cache_dir="/tmp/batchflow_cache"):
        self.mode = mode
        if mode == "redis":
            self.client = redis.Redis(host=redis_host, port=redis_port, decode_responses=False)
        elif mode == "disk":
            os.makedirs(cache_dir, exist_ok=True)
            self.cache_dir = cache_dir
        else:
            raise ValueError(f"Unsupported cache mode: {mode}")

    # ---------- Redis ----------
    def _redis_key(self, batch_id):
        return f"batch:{batch_id}"

    def get_from_redis(self, batch_id):
        data = self.client.get(self._redis_key(batch_id))
        return pickle.loads(data) if data else None

    def put_to_redis(self, batch_id, tensor_data):
        self.client.set(self._redis_key(batch_id), pickle.dumps(tensor_data))

    # ---------- Disk ----------
    def _disk_path(self, batch_id):
        return os.path.join(self.cache_dir, f"{batch_id}.pt")

    def get_from_disk(self, batch_id):
        path = self._disk_path(batch_id)
        if os.path.exists(path):
            return torch.load(path)
        return None

    def put_to_disk(self, batch_id, tensor_data):
        path = self._disk_path(batch_id)
        torch.save(tensor_data, path)

    # ---------- Unified ----------
    def get(self, batch_id):
        if self.mode == "redis":
            return self.get_from_redis(batch_id)
        return self.get_from_disk(batch_id)

    def put(self, batch_id, tensor_data):
        if self.mode == "redis":
            self.put_to_redis(batch_id, tensor_data)
        else:
            self.put_to_disk(batch_id, tensor_data)
