import time
import io
import logging
from typing import List, Optional, Tuple
import redis
import grpc
import lz4.frame
import torch
from dataclasses import dataclass
from torch.utils.data import IterableDataset, get_worker_info
from google.protobuf.empty_pb2 import Empty
from grpc import RpcError
from batchflow.protos import batchflow_pb2 as mbaas_pb2
from batchflow.protos import batchflow_pb2_grpc as mbaas_pb2_grpc

options = [
    ('grpc.max_send_message_length', 100 * 1024 * 1024),  # 100 MB
    ('grpc.max_receive_message_length', 100 * 1024 * 1024),
]

# ----------------- Metrics -----------------
@dataclass
class DataloadMetrics:
    batch_id: str
    cache_polling_time: float
    fetch_time: float
    transform_time: float
    cache_hit: bool
    batch_is_cached: bool
    grpc_overhead: float
    total_time: float


# ----------------- Dataset -----------------
class BatchFlowTorchDataset(IterableDataset):
    def __init__(self,
                 dispatcher_host: str,
                 dispatcher_port: int,
                 job_id: str,
                 batches_per_epoch: int,
                 logger: logging.Logger,
                 cache_host: str = None,
                 cache_port: int = None):

        super().__init__()
        self.job_id = job_id
        self.batches_per_epoch = batches_per_epoch
        self.logger = logger
        self.dispatcher_host = dispatcher_host
        self.dispatcher_port = dispatcher_port
        self.cache_host = cache_host
        self.cache_port = cache_port

        # Lazy-init clients
        self._dispatcher_stub = None
        self._dispatcher_channel = None
        self._worker_channels = {}
        self._cache_client = None

    # ---------- Dispatcher RPC ----------
    @property
    def dispatcher_stub(self):
        if self._dispatcher_stub is None:
            self._dispatcher_channel = grpc.insecure_channel(
                f"{self.dispatcher_host}:{self.dispatcher_port}"
            )
            self._dispatcher_stub = mbaas_pb2_grpc.BatchFlowServiceStub(self._dispatcher_channel)
        return self._dispatcher_stub

    @property
    def cache_client(self):
        if self._cache_client is None and self.cache_host and self.cache_port:
            self._cache_client = redis.StrictRedis(host=self.cache_host, port=self.cache_port)
        return self._cache_client

    def _request_next_batch_metadata(self):
        time_start = time.perf_counter()
        req = mbaas_pb2.NextBatchRequest(job_id=self.job_id)
        try:
            response = self.dispatcher_stub.GetNextBatch(req)
            batch_id = response.batch.batch_id
            samples = self.parse_samples(response.batch.sample_ids)
            transform_pipeline = response.batch.transform_pipeline_json
            cache_status = response.batch.cache_status
            use_compression = response.batch.use_compression
            dataset_path = response.batch.dataset_path
            cache_host = response.cache_endpoint.host
            cache_port = response.cache_endpoint.port
            error_message = response.error_message

        except RpcError as e:
            if e.code() == grpc.StatusCode.UNAVAILABLE:
                self.logger.warning("Dispatcher unavailable, reconnecting...")
                self._dispatcher_stub = None
                resp = self.dispatcher_stub.GetNextBatch(req)
            else:
                raise
        time_elapsed = time.perf_counter() - time_start
        print(f"GetNextBatch took {time_elapsed:.3f}s")
        return (batch_id, samples, transform_pipeline,
                cache_status, use_compression, dataset_path, cache_host, cache_port)  

    # ---------- Tensor decode ----------
    def _deserialize_batch(self, blob, compression="lz4"):
        if compression == "lz4":
            blob = lz4.frame.decompress(blob)
        with io.BytesIO(blob) as buffer:
            return torch.load(buffer, map_location="cpu")

    # ---------- Torch Dataset ----------
    def __len__(self): 
        return self.batches_per_epoch
    
    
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
            cached = self.cache_client.get(batch_key)
            if cached:
                return 0.0, cached  # immediate hit, no waiting
        except Exception as e:
            logging.warning(f"[Attempt 0] Failed to get {batch_key}: {e}")

        # --- Miss: now start waiting timer ---
        start_wait = time.perf_counter()

        for attempt in range(1, max_retries + 1):
            try:
                cached = self.cache_client.get(batch_key)
                if cached:
                    waited = time.perf_counter() - start_wait
                    return waited, cached
            except Exception as e:
                logging.warning(f"[Attempt {attempt}] Failed to get {batch_key}: {e}")

            if attempt < max_retries:
                time.sleep(retry_interval)

        waited = time.perf_counter() - start_wait
        return waited, None

    def parse_samples(self, sample_msgs) -> List[tuple]:
        """Convert proto Sample messages -> list of (uri, int(label))."""
        parsed = []
        for s in sample_msgs:
            try:
                parsed.append((s.uri, int(s.label)))
            except ValueError:
                parsed.append((s.uri, -1))  # fallback
        return parsed
        
    #  --- Step 4: Notify server ---
    def _acknowledge_batch_consumed(self, batch_id: str):
        time_start = time.perf_counter()
        req = mbaas_pb2.JobAcknowledgeBatchRequest(
            job_id=self.job_id,
            batch_id=batch_id,
        )
        self.dispatcher_stub.AcknowledgeBatch(req)
        time_elapsed = time.perf_counter() - time_start
        print(f"AcknowledgeBatch took {time_elapsed:.3f}s")


    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            start, end = 0, self.batches_per_epoch
        else:
            per_worker = self.batches_per_epoch // worker_info.num_workers
            start = worker_info.id * per_worker
            end = (self.batches_per_epoch if worker_info.id == worker_info.num_workers - 1 
                else start + per_worker)

        for _ in range(start, end):
            while True:
                grpc_overhead = 0.0
                request_start = time.perf_counter()
                batch_id, samples, transform_pipeline, cache_status, use_compression, dataset_path, cache_host, cache_port = self._request_next_batch_metadata()
                grpc_overhead += time.perf_counter() - request_start

                if cache_host != self.cache_host:
                    self.cache_host = cache_host
                    self.cache_port = cache_port
                    self.logger.debug(f"Updated cache address to {self.cache_host}:{self.cache_port}")

                fetch_start = time.perf_counter()
                blob = None
                total_polling_time = 0.0
                cache_hit = False

                try:
                    if cache_status.lower() != 'not_cached':
                        polling_time, blob = self.get_cached_batch(batch_id, max_retries=1, retry_interval=0.05)
                        total_polling_time += polling_time
                        cache_hit = blob is not None

                    if blob is None:
                        self.logger.debug(f"Cache miss for {batch_id}, regenerating batch...")
                        











                        total_polling_time += polling_time

                    if blob is None:
                        raise RuntimeError("Batch blob empty after both cache + worker attempts")

                except Exception as e:
                    self.logger.error(f"Failed to fetch batch {batch_id}: {e}")
                    continue

                fetch_elapsed = time.perf_counter() - fetch_start
                transform_start = time.perf_counter()

                inputs, labels = self._deserialize_batch(blob)
                transform_elapsed = time.perf_counter() - transform_start
                total_elapsed = time.perf_counter() - fetch_start
    
                request_start = time.perf_counter()
                self._acknowledge_batch_consumed(batch_id)
                grpc_overhead += time.perf_counter() - request_start

                yield (inputs, labels), DataloadMetrics(
                    batch_id=batch_id,
                    cache_polling_time=total_polling_time,
                    fetch_time=fetch_elapsed,
                    transform_time=transform_elapsed,
                    cache_hit=cache_hit,
                    batch_is_cached=True,
                    grpc_overhead=grpc_overhead,
                    total_time=total_elapsed,
                )
                break
