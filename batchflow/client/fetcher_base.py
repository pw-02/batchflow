import json
import redis
import grpc
from grpc import RpcError
import time
import lz4.frame
import boto3
from io import BytesIO
from typing import Any, List, Optional, Tuple
from google.protobuf.empty_pb2 import Empty
from batchflow.protos import batchflow_pb2 as mbaas_pb2
from batchflow.protos import batchflow_pb2_grpc as mbaas_pb2_grpc
from batchflow.client.s3_loader_factory import ImageFolderS3Loader
import logging
logger = logging.getLogger(__name__)


class BatchFetcherBase:
    def __init__(self, 
                 job_id, 
                 dataset_path,
                 grpc_host, 
                 grpc_port,
                 cache_host, 
                 cache_port):
        
        self.job_id = job_id
        self.grpc_host = grpc_host
        self.grpc_port = grpc_port
        self.cache_host = cache_host
        self.cache_port = cache_port
        self.use_compression = True
        self.use_cache = bool(cache_host and cache_port)
        self.s3_client = None
        # logger = logging.getLogger(__name__)

        self._channel = None
        self._stub = None
        #  self._channel = grpc.insecure_channel(f"{grpc_host}:{grpc_port}")
        # self._stub = mbaas_pb2_grpc.BatchFlowServiceStub( self._channel)

        if self.use_cache:
            self.cache = redis.StrictRedis(host=cache_host, port=cache_port)
        else:
            self.cache = None

        self.s3_loader = ImageFolderS3Loader(
            dataset_location=dataset_path,
            use_local_folder=False)
    
    @property
    def stub(self):
        if self._stub is None:
            # create channel lazily in worker process
            self._channel = grpc.insecure_channel(f"{self.grpc_host}:{self.grpc_port}")
            self._stub = mbaas_pb2_grpc.BatchFlowServiceStub(self._channel)
        return self._stub

    def close_grpc_channel(self):
         self._channel.close()

    def test_grpc_connection(self):
        try:
            response = self._stub.Ping(Empty())
            return response.message == "pong"
        except grpc.RpcError as e:
            print(f"gRPC connection failed: {e}")
            return False


    def request_next_batch_metadata(self) -> dict:
        request = mbaas_pb2.NextBatchRequest(job_id=self.job_id)

        try:
            response = self.stub.GetNextBatch(request)
        except RpcError as e:
            # Handle only "UNAVAILABLE" / broken socket
            if e.code() == grpc.StatusCode.UNAVAILABLE:
                # Log it for debugging
                logger.warning(
                    f"[{self.job_id}] gRPC channel unavailable in worker, recreating stub..."
                )
                # Recreate channel + stub in *this* process
                self._channel = grpc.insecure_channel(f"{self.grpc_host}:{self.grpc_port}")
                self._stub = mbaas_pb2_grpc.BatchFlowServiceStub(self._channel)

                # Retry once
                response = self._stub.GetNextBatch(request)
            else:
                # re-raise if it’s some other gRPC error
                raise

        return {
            "batch_id": response.batch.batch_id,
            "samples": json.loads(response.batch.samples),
            "cache_status": response.batch.cache_status,
            "cache_on_miss": response.cache_on_miss,
        }


    # def request_next_batch_metadata(self) -> dict:
    #     request = mbaas_pb2.NextBatchRequest(job_id=self.job_id)
    #     response = self.stub.GetNextBatch(request)  # <-- stub is created here if needed
    #     return {
    #         "batch_id": response.batch.batch_id,
    #         "samples":  json.loads(response.batch.samples),
    #         "cache_on_miss": response.cache_on_miss,
    #     }
    
    def notify_batch_consumed(self, batch_id, batch_is_cached):
        request = mbaas_pb2.NotifyBatchConsumedRequest(job_id=self.job_id, 
                                                       batch_id=batch_id, 
                                                       is_cached=batch_is_cached)
        self.stub.NotifyBatchConsumed(request)



    def get_cached_batch(
        self, batch_key: str, max_retries: int = 0, retry_interval: float = 0.5
    ) -> Tuple[float, Optional[bytes]]:
        """
        Try to get batch from cache, retrying if not found.
        Returns (waiting_time, data) where waiting_time is how long we spent
        waiting *after the first miss* until the batch was found.
        """

        if not getattr(self, "use_cache", True):
            return 0.0, None

        # --- First attempt ---
        try:
            cached = self.cache.get(batch_key)
            if cached:
                return 0.0, cached  # immediate hit, no waiting
        except Exception as e:
            logging.warning(f"[Attempt 0] Failed to get {batch_key}: {e}")

        # --- Miss: now start waiting timer ---
        start_wait = time.perf_counter()

        for attempt in range(1, max_retries + 1):
            try:
                cached = self.cache.get(batch_key)
                if cached:
                    waited = time.perf_counter() - start_wait
                    return waited, cached
            except Exception as e:
                logging.warning(f"[Attempt {attempt}] Failed to get {batch_key}: {e}")

            if attempt < max_retries:
                time.sleep(retry_interval)

        waited = time.perf_counter() - start_wait
        return waited, None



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
                logger.warning(f"[Attempt {attempt}] Cache insert failed for {batch_key}: {e}")

                if "oom" in err_str or "memory" in err_str:
                    # Ask coordinator for eviction
                    req = mbaas_pb2.EvictBatchRequest(batch_id=batch_key)
                    resp = self.stub.RequestEviction(req)
                    if resp and resp.did_evict_batch:
                        evicted_batch_id = resp.evicted_batch_id
                        logger.debug(f"Coordinator evicted {evicted_batch_id} to make space for {batch_key}")
                        attempt += 1
                        continue  # retry the insert
                    else:
                        # msg = resp.message if resp else "no response"
                        # logging.warning(f"Eviction denied/failed for {batch_key}: {msg}")
                        return False
                else:
                    # Some other error, not OOM
                    # logging.error(f"Non-eviction error inserting {batch_key}: {e}")
                    attempt += 1
                    continue 
                
        # If loop exits without success
        logger.error(f"Failed to cache batch {batch_key} after {max_retries} retries.")
        return False

    # def set_cached_batch(self, batch_key: str, data: bytes, max_retries=1, eviction_candidate_key: str = None) -> Tuple[bool, Optional[str]]:
    #     if not self.use_cache:
    #         return False, None

    #     attempt = 0
    #     eviction_attempted = False
    #     evicted_key = None

    #     while attempt <= max_retries:
    #         try:
    #             self.cache.set(batch_key, data)
    #             return True, evicted_key
    #         except Exception as e:
    #             logging.debug(f"[RETRY {attempt}] Failed to cache batch '{batch_key}': {e}")

    #             if eviction_candidate_key and not eviction_attempted:
    #                 try:
    #                     deleted = self.cache.delete(eviction_candidate_key)
    #                     if deleted == 1:
    #                         evicted_key = eviction_candidate_key
    #                         logging.debug(f"Evicted candidate batch '{evicted_key}' from cache.")
    #                     else:
    #                         logging.warning(f"Eviction candidate '{eviction_candidate_key}' did not exist.")
    #                 except Exception as evict_err:
    #                     logging.warning(f"Failed to evict candidate '{eviction_candidate_key}': {evict_err}")
    #                 eviction_attempted = True

    #             attempt += 1
    #             if attempt <= max_retries:
    #                 time.sleep(min(2 ** attempt * 0.1, 1.0))  # Exponential backoff

    #     logging.warning(f"Failed to cache batch '{batch_key}' after {max_retries} retries. Eviction candidate: '{eviction_candidate_key}'. Evicted: '{evicted_key}'")
    #     return False, evicted_key
    
    def get_cache_size(self):
        return int(self.cache.dbsize()) if self.use_cache else 0

    def decompress(self, data: bytes) -> bytes:
        return lz4.frame.decompress(data) if self.use_compression else data

    def compress(self, data: bytes) -> bytes:
        return lz4.frame.compress(data) if self.use_compression else data

    def fetch_batch(self) -> dict:
        raise NotImplementedError("Subclasses must implement fetch_batch()")
    
    def get_dataset_info(self) -> dict:
        """Fetch dataset information from the server."""
        request = mbaas_pb2.DatasetInfoRequest(job_id=self.job_id)
        response = self._stub.GetDatasetInfo(request)
        return {
            "dataset_name": response.dataset_name,
            "dataset_path": response.path,
            "num_samples": response.num_samples,
            "num_classes": response.num_classes,
            "batch_size": response.batch_size,
            "num_partitions": response.num_partitions,
        }
