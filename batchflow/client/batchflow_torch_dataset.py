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
from batchflow.protos import worker_pb2, worker_pb2_grpc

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
                 redis_host: str = None,
                 redis_port: int = None):

        super().__init__()
        self.job_id = job_id
        self.batches_per_epoch = batches_per_epoch
        self.logger = logger
        self.dispatcher_host = dispatcher_host
        self.dispatcher_port = dispatcher_port
        self.redis_host = redis_host
        self.redis_port = redis_port

        # Lazy-init clients
        self._dispatcher_stub = None
        self._dispatcher_channel = None
        self._worker_channels = {}
    
        self._redis_client = None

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
    def redis_client(self):
        if self._redis_client is None and self.redis_host and self.redis_port:
            self._redis_client = redis.StrictRedis(host=self.redis_host, port=self.redis_port)
        return self._redis_client

    def _request_next_batch_metadata(self):
        time_start = time.perf_counter()
        req = mbaas_pb2.NextBatchRequest(job_id=self.job_id)
        try:
            resp = self.dispatcher_stub.GetNextBatch(req)
            batch = resp.batch
            # batch_id = resp.batch.batch_id
            # samples = resp.batch.sample_ids
            # transform_pipeline = resp.batch.transform_pipeline_json
            cache_status = resp.batch.cache_status
            dataset_path = resp.dataset_path
            use_compression = resp.use_compression
            worker_address = resp.worker_address
            redis_host = resp.redis_host
            redis_port = resp.redis_port
            error_message = resp.error_message

        except RpcError as e:
            if e.code() == grpc.StatusCode.UNAVAILABLE:
                self.logger.warning("Dispatcher unavailable, reconnecting...")
                self._dispatcher_stub = None
                resp = self.dispatcher_stub.GetNextBatch(req)
            else:
                raise
        time_elapsed = time.perf_counter() - time_start
        print(f"GetNextBatch took {time_elapsed:.3f}s")
        return (batch, dataset_path, worker_address, use_compression, cache_status, redis_host, redis_port)


    # ---------- Worker RPC ----------
    def _stream_with_retry(self, worker_stub, req, max_retries=20, backoff=0.2):
        attempt, polling_start = 0, time.perf_counter()
        while attempt < max_retries:
            try:
                chunks = []
                for chunk in worker_stub.StreamBatch(req):
                    chunks.append(chunk.tensor_chunk)
                polling_elapsed = time.perf_counter() - polling_start
                return b"".join(chunks), polling_elapsed
            except grpc.RpcError as e:
                if e.code() == grpc.StatusCode.NOT_FOUND:
                    self.logger.debug(f"Batch {req.batch.batch_id} not ready, retry {attempt+1}")
                    time.sleep(backoff * (2 ** attempt))
                    attempt += 1
                else:
                    raise
        raise RuntimeError(f"Batch {req.batch.batch_id} not available after {max_retries} retries")

    # ---------- Tensor decode ----------
    def _deserialize_batch(self, blob, compression="lz4"):
        # if compression == "lz4":
        #     blob = lz4.frame.decompress(blob)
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
            cached = self.redis_client.get(batch_key)
            if cached:
                return 0.0, cached  # immediate hit, no waiting
        except Exception as e:
            logging.warning(f"[Attempt 0] Failed to get {batch_key}: {e}")

        # --- Miss: now start waiting timer ---
        start_wait = time.perf_counter()

        for attempt in range(1, max_retries + 1):
            try:
                cached = self.redis_client.get(batch_key)
                if cached:
                    waited = time.perf_counter() - start_wait
                    return waited, cached
            except Exception as e:
                logging.warning(f"[Attempt {attempt}] Failed to get {batch_key}: {e}")

            if attempt < max_retries:
                time.sleep(retry_interval)

        waited = time.perf_counter() - start_wait
        return waited, None

    def _fetch_batch_from_worker(self, worker_address, batch_id, samples, transform_pipeline_json,
                                 dataset_path, use_compression, max_retries=5,  backoff=0.2):

        if worker_address not in self._worker_channels:
            self._worker_channels[worker_address] = grpc.insecure_channel(worker_address, options=options)
        worker_stub = worker_pb2_grpc.WorkerServiceStub(self._worker_channels[worker_address])
        
        req = worker_pb2.BatchRequest(
            batch=worker_pb2.Batch(
                batch_id=batch_id,
                samples=[worker_pb2.Sample(uri=s[0], label=s[1]) for s in samples],
                 transform_pipeline=transform_pipeline_json),
            dataset_path=dataset_path,
            use_compression=use_compression)
        
        attempt, polling_start = 0, time.perf_counter()
        
        while attempt < max_retries:
            try:
                chunks = [chunk.tensor_chunk for chunk in worker_stub.StreamBatch(req)]
                polling_elapsed = time.perf_counter() - polling_start
                return polling_elapsed, b"".join(chunks)
            except grpc.RpcError as e:
                if e.code() == grpc.StatusCode.NOT_FOUND:
                    self.logger.debug(f"Batch {batch_id} not ready, retry {attempt+1}")
                    time.sleep(backoff * (2 ** attempt))
                    attempt += 1
                else:
                    raise
        raise RuntimeError(f"Batch {batch_id} not available after {max_retries} retries")
    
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
    def _notify_batch_consumed(self, batch_id, worker_address):
        time_start = time.perf_counter()
        req = mbaas_pb2.NotifyBatchConsumedRequest(
            job_id=self.job_id,
            batch_id=batch_id,
            worker_address=worker_address,
        )
        self.dispatcher_stub.NotifyBatchConsumed(req)
        time_elapsed = time.perf_counter() - time_start
        print(f"NotifyBatchConsumed took {time_elapsed:.3f}s")

    def _report_batch_unavailable(self, batch_id, worker_address, reason: str):
        req = mbaas_pb2.ReportBatchUnavailableRequest(
            job_id=self.job_id,
            batch_id=batch_id,
            worker_address=worker_address,
            reason=reason,
        )
        self.dispatcher_stub.ReportBatchUnavailable(req)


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
                batch, dataset_path, worker_address, use_compression, cache_status, redis_host, redis_port = self._request_next_batch_metadata()
                batch_id = batch.batch_id
                samples = self.parse_samples(batch.samples)
                transform_pipeline = batch.transform_pipeline
                
                grpc_overhead += time.perf_counter() - request_start

                if redis_host != self.redis_host:
                    self.redis_host = redis_host
                    self.redis_port = redis_port
                    self.logger.debug(f"Updated Redis port to {self.redis_port}")

                fetch_start = time.perf_counter()
                blob = None
                total_polling_time = 0.0
                cache_hit = False

                try:
                    # if cache_status.lower() != 'not_cached':
                    #     polling_time, blob = self.get_cached_batch(batch_id, max_retries=1, retry_interval=0.05)
                    #     total_polling_time += polling_time
                    #     cache_hit = blob is not None

                    if blob is None:
                        self.logger.debug(f"Cache miss for {batch_id}, fetching from worker {worker_address}")
                        # request_start = time.perf_counter()
                        polling_time, blob = self._fetch_batch_from_worker(
                            worker_address=worker_address,
                            batch_id=batch_id,
                            samples=samples,
                            transform_pipeline_json=transform_pipeline,
                            dataset_path=dataset_path,
                            use_compression=use_compression,
                        )

                        # grpc_overhead += time.perf_counter() - request_start
                        total_polling_time += polling_time

                    if blob is None:
                        raise RuntimeError("Batch blob empty after both cache + worker attempts")

                except Exception as e:
                    self.logger.error(f"Failed to fetch batch {batch_id}: {e}")
                    request_start = time.perf_counter()
                    self._report_batch_unavailable(batch_id, worker_address, reason=str(e))
                    grpc_overhead += time.perf_counter() - request_start
                    continue

                fetch_elapsed = time.perf_counter() - fetch_start
                transform_start = time.perf_counter()
                
                inputs, labels = self._deserialize_batch(blob)
                transform_elapsed = time.perf_counter() - transform_start
                total_elapsed = time.perf_counter() - fetch_start

                request_start = time.perf_counter()
                self._notify_batch_consumed(batch_id, worker_address)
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
