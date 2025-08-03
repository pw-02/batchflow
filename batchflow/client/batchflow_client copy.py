from io import BytesIO
import time
from typing import Tuple
from google.protobuf.empty_pb2 import Empty
import json
from queue import Empty
import lz4
import redis
import grpc
import torch
from batchflow.protos import batchflow_pb2 as mbaas_pb2
from batchflow.protos import batchflow_pb2_grpc as mbaas_pb2_grpc
from torchvision import transforms as T
from batchflow.client.s3_loader_factory import S3Loader
import logging

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

class BatchFetcher:
    def __init__(self, job_id,
                 grpc_host="localhost", grpc_port=50051,
                 s3_loader: S3Loader = None,
                 cache_host=None, cache_port=None):
        self.grpc_host = grpc_host
        self.grpc_port = grpc_port
        self.cache_host = cache_host
        self.cache_port = cache_port
        if not self.cache_host or not self.cache_port:
            self.use_cache = False
        else:
            self.use_cache = True
        self.job_id = job_id
        self.use_compression = True  # Default to using compression
        self.s3_loader = s3_loader
        # gRPC channel to MBaaS
        self.channel = grpc.insecure_channel(f"{grpc_host}:{grpc_port}")
        self.stub = mbaas_pb2_grpc.BatchFlowServiceStub(self.channel)
        self.cache = None
        self._initialize_cache_client()

    def _initialize_cache_client(self):
        """Initialize Redis cache client if not already connected."""
        if self.cache is None:
            self.cache = redis.StrictRedis(host=self.cache_host, port=self.cache_port)

    def test_connection(self):
        try:
            response = self.stub.Ping(Empty())
            return response.message == "pong"
        except grpc.RpcError as e:
            print(f"gRPC connection failed: {e}")
            return False

    def request_batch_metadata(self):
        request = mbaas_pb2.BatchRequest(job_id=self.job_id)
        response = self.stub.GetBatch(request)
        return {
            "batch_key": response.batch_key,
            "samples": list(response.samples),
            "is_cached": response.is_cached,
            "use_compression": True,  # Assuming compression is always used
            # "transforms": eval(response.transforms_json)  # Expecting a dict
        }

    def close_grpc_channel(self):
        self.channel.close()
    
    def get_cached_minibatch_with_retries(self, batch_id, max_retries=0, retry_interval=0.5):
        """Attempts to load a batch from cache, retrying if it fails."""
        self._initialize_cache_client()
        attempt = 0
        minibatch = None
        while attempt <= max_retries:
            try:
                minibatch = self.cache.get(batch_id)
                if minibatch:
                    break
            except Exception as e:
                # logging.warning(f"[REDIS ERROR] Attempt {attempt + 1} failed for batch {batch_id}: {e}")
                pass
            attempt += 1
            if attempt <= max_retries:
                time.sleep(retry_interval)  # exponential backoff
            # logging.warning(f"[CACHE MISS] Batch {batch_id} not found after {max_retries} retries.")
        return minibatch
    
    def deserialize_batch_tensor(self, batch_bytes: bytes) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_compression:
            batch_bytes = lz4.frame.decompress(batch_bytes)
        
        with BytesIO(batch_bytes) as buffer:
            batch_data, batch_labels = torch.load(buffer)
        
        return batch_data, batch_labels
    
    def serialize_batch_tensor(self, batch_data: torch.Tensor, batch_labels: torch.Tensor) -> bytes:
        with BytesIO() as buffer:
            torch.save((batch_data, batch_labels), buffer)
            raw_bytes = buffer.getvalue()
        if self.use_compression:
            raw_bytes = lz4.frame.compress(raw_bytes)
        return raw_bytes
    
    def cache_minibatch_with_retries(self,
                                  batch_id: str,
                                  minibatch: bytes,
                                  max_retries: int = 2,
                                  retry_interval: float = 0.0,
                                  eviction_candidate_key: str = None) -> bool:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")

        self._initialize_cache_client()
        retries = 0
        eviction_attempted = False
        evicted_key = None

        while retries <= max_retries:
            try:
                self.cache.set(batch_id, minibatch)
                return True, evicted_key
            except Exception as e:
                logging.debug(f"[RETRY {retries}] Failed to cache batch '{batch_id}': {e}")

                # Attempt eviction once
                if eviction_candidate_key and not eviction_attempted:
                    try:
                        deleted = self.cache.delete(eviction_candidate_key)
                        if deleted == 1:
                            evicted_key = eviction_candidate_key
                            logging.debug(f"Evicted candidate batch '{evicted_key}' from Redis.")
                        else:
                            logging.warning(f"Eviction candidate '{eviction_candidate_key}' did not exist.")
                    except Exception as evict_err:
                        logging.warning(f"Failed to evict candidate '{eviction_candidate_key}': {evict_err}")
                    eviction_attempted = True

                retries += 1
                if retries <= max_retries:
                    time.sleep(retry_interval)

        logging.warning(f"Failed to cache batch '{batch_id}' after {max_retries} retries. Eviction candidate: '{eviction_candidate_key}'. Evicted: '{evicted_key}'")
        return False, evicted_key
    



    def fetch_batch(self):
        iter_start = time.perf_counter()

        meta = self.request_batch_metadata()
        batch_key = meta["batch_key"]
        sample_list = meta["samples"]
        should_cache = not meta["is_cached"]
        eviction_candidate = meta.get("eviction_candidate", None)

        grpc_overhead = time.perf_counter() - iter_start
        cache_hit = False
        fetch_time = transform_time = 0.0
        evicted_key = None
        batch_is_cached = False
        cached_data = None

        if self.use_cache:
            fetch_start = time.perf_counter()
            cached_data = self.get_cached_minibatch_with_retries(batch_key)
            fetch_time = time.perf_counter() - fetch_start

        if cached_data:
            decode_start = time.perf_counter()
            batch_data, batch_labels = self.deserialize_batch_tensor(cached_data)
            transform_time = time.perf_counter() - decode_start
            cache_hit = True
            batch_is_cached = True
        else:
            batch_data, batch_labels, s3_fetch_time, transform_time = self.s3_loader.load_batch(sample_list)
            fetch_time = s3_fetch_time
            convert_start = time.perf_counter()
            batch_data = torch.stack(batch_data)
            batch_labels = torch.tensor(batch_labels, dtype=torch.long)
            transform_time += time.perf_counter() - convert_start

            if should_cache and self.use_cache:
                encode_start = time.perf_counter()
                serialized = self.serialize_batch_tensor(batch_data, batch_labels)
                success, evicted_key = self.cache_minibatch_with_retries(
                    batch_key, serialized, max_retries=1, eviction_candidate_key=eviction_candidate
                )
                transform_time += time.perf_counter() - encode_start
                if success:
                    batch_is_cached = True
                if evicted_key:
                    logging.info(f"Batch {batch_key} evicted key: {evicted_key}")
        
        # report_start = time.perf_counter()
        # mini_batch_client.report_job_update(
        #     job_id=self.job_id,
        #     processed_batch_id=batch_id,
        #     batch_is_cached=batch_is_cached,
        #     eviction_candidate_batch_id=eviction_candidate,
        #     evicted_batch_id=evicted_key
        # )
        # grpc_overhead += time.perf_counter() - report_start
        total_time = time.perf_counter() - iter_start

        return {
            "batch_key": batch_key,
            "batch_data": batch_data,
            "batch_labels": batch_labels,
            "grpc_overhead": grpc_overhead,
            "fetch_time": fetch_time,
            "transform_time": transform_time,
            "cache_hit": cache_hit,
            "batch_is_cached": batch_is_cached,
            "evicted_key": evicted_key,
            "total_time": total_time
        }








        
        client.end_job(job_id)
    
if __name__ == "__main__":
    pass

