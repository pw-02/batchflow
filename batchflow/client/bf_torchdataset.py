from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import os
import time
from typing import List
import torch
from torch.utils.data import IterableDataset
import grpc
from google.protobuf.json_format import MessageToDict
from batchflow.client.batchflow_client import BatchFlowClient  # your gRPC wrapper
from batchflow.client.transforms import build_torch_transform  # placeholder for any transforms
from batchflow.client.cache_client import CacheClient  # placeholder for cache client
from batchflow.backup.disk_loader_factory import S3Loader  # placeholder for data loader
from batchflow.client.s3_loader import ImageFolderS3Loader

@dataclass
class DataloadMetrics:
    batch_id: str
    fetch_time: float
    transform_time: float
    cache_insert_time: float
    cache_hit: bool
    cached_batch_after_miss: bool
    grpc_overhead: float
    total_time: float


class BatchFlowIterableDataset(IterableDataset):
    """
    Base class that handles:
      • gRPC connection / job lifecycle
      • batch iteration and acknowledgment
      • common dataset metadata
    Subclasses must implement `_load_sample(path)` to load one sample.
    """

    def __init__(self, 
                 server_address: str, 
                 dataset_details: dict, 
                 job_id: str, 
                 dataset_name: str, 
                 logger: logging.Logger,
                 dry_run: bool = False):
        
        super().__init__()
        self.server_address = server_address
        # self.dataset_details = dataset_details
        self.job_id = job_id
        self.dataset_name = dataset_name
        self.logger = logger or logging.getLogger(__name__)
        self.use_compression = dataset_details.get('use_compression', False)
        self.transform_pipeline_json = json.loads(dataset_details.get('transformPipeline', 0))  # placeholder for any transforms
        self.batches_per_epoch = dataset_details.get('numBatches', 0)
        self.shuffled = dataset_details.get('shuffle')
        self.root_path = dataset_details.get('path')
        self.batch_size = dataset_details.get('batchSize')
        self.num_samples = dataset_details.get('numSamples')
        self.num_classes = dataset_details.get('numClasses')
        self.use_cache = dataset_details.get('useCache')
        self.cache_host = dataset_details.get('cacheHost')
        self.cache_port = dataset_details.get('cachePort')

        #verify transform pipeline
        self.transform = build_torch_transform(self.transform_pipeline_json)
        # runtime state
        self.s3_client = None
        self.bf_client: BatchFlowClient | None = None
        self.cache_client: CacheClient | None = None

        self.cache_dir = None # placeholder for disk cache path
        self.dry_run = dry_run
        if self.dry_run:
            self.logger.info(f"[BatchFlowDataset] Dry run mode enabled for dataset '{self.dataset_name}'")

    # ---------------------------------------------------------------------
    # Factory constructor to abstract job creation & dataset info
    # ---------------------------------------------------------------------
    @classmethod
    def from_server(cls, server_address: str, dataset_name: str, dry_run: bool = False, logger: logging.Logger = None):
        """
        Creates the dataset by:
          1. Connecting to the BatchFlow gRPC service
          2. Fetching dataset details
          3. Creating a new job
          4. Closing the temporary control client
        """
        client = BatchFlowClient(server_address)
        dataset_details = client.get_dataset_details(dataset_name)
        job_id = client.create_job(dataset_name)
        client.close()
        return cls(
            server_address=server_address,
            dataset_details=dataset_details,
            job_id=job_id,
            dataset_name=dataset_name,
            dry_run=dry_run,
            logger=logger
        )

    # ---------------------------------------------------------------------
    # Internal: create or reuse gRPC client per worker process
    # ---------------------------------------------------------------------
    def _ensure_bf_client(self):
        if self.bf_client is None:
            self.bf_client = BatchFlowClient(self.server_address)
        return self.bf_client
    
    def _ensure_cache_client(self):
        if self.cache_host is None or self.cache_port is None:
            return None

        if self.cache_client is None or self.cache_host != self.cache_host or self.cache_port != self.cache_port:
            # Placeholder for real cache client initialization
            self.cache_client = CacheClient(redis_host=self.cache_host, 
                                            redis_port=self.cache_port,
                                            cache_dir=self.cache_dir,
                                            use_compression=self.use_compression,
                                            logger=self.logger)
        return self.cache_client

    def _ensure_s3_client(self):
        if self.s3_client is None:
            self.s3_client = ImageFolderS3Loader(dataset_location=self.root_path)
        return self.s3_client

    def parse_samples(self, samples) -> List[tuple]:
        """Convert proto Sample messages -> list of (path, int(label))."""
        parsed = []
        for s in samples:
            try:
                parsed.append((s.path, int(s.label)))
            except ValueError:
                parsed.append((s.path, -1))  # fallback
        return parsed


    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label
    
    def __len__(self):
        return self.batches_per_epoch
    # -----------------------------------------------------------------
    # IterableDataset interface
    # ---------------------------------------------------------------------
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            start, end = 0, self.batches_per_epoch
        else:
            per_worker = self.batches_per_epoch // worker_info.num_workers
            start = worker_info.id * per_worker
            end = (self.batches_per_epoch if worker_info.id == worker_info.num_workers - 1 
                else start + per_worker)

        self._ensure_bf_client() 
        self._ensure_cache_client() if self.use_cache else None
        self._ensure_s3_client()

        for _ in range(start, end):
            with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
                while True:
                    grpc_overhead = 0.0
                    cache_hit = False
                    batch_is_cached = False
                    total_fetch_time = 0.0
                    total_transform_time = 0.0
                    total_cache_insert_time = 0.0
                    cached_batch_after_miss = False
                    start_time = time.perf_counter()
                    try:
                        next_batch_request_start = time.perf_counter()
                        response = self.bf_client.next_batch(self.job_id)
                        grpc_overhead += time.perf_counter() - next_batch_request_start
                    
                    except grpc.RpcError as e:
                        print(f"[BatchFlowDataset] gRPC error for job {self.job_id}: {e}")
                        break

                    batch_id = response.batch.batch_id
                    samples = self.parse_samples(response.batch.samples)

                    # -----------------------------------------------------
                    # 🧪 DRY-RUN MODE: skip I/O but still use real gRPC IDs
                    # -----------------------------------------------------
                    if self.dry_run:
                        dummy_batch_size = self.batch_size or 8
                        num_classes = self.num_classes or 10

                        x = torch.randn(dummy_batch_size, 3, 32, 32)
                        y = torch.randint(0, num_classes, (dummy_batch_size,))

                        metrics = DataloadMetrics(
                            batch_id=batch_id,
                            fetch_time=0.0,
                            transform_time=0.0,
                            cache_insert_time=0.0,
                            cache_hit=False,
                            cached_batch_after_miss=False,
                            grpc_overhead=grpc_overhead,
                            total_time=time.perf_counter() - start_time,
                        )

                        # acknowledge the batch like normal
                        self.bf_client.acknowledge_batch(self.job_id, batch_id)

                        yield (x, y), metrics
                        continue
                    # -----------------------------------------------------
                    # normal mode
                    cache_status = response.batch.cache_status
                    batch_inputs, batch_labels = None, None

                    if self.use_cache:
                        res = self.cache_client.get(batch_id)
                        if res:
                            batch, fetch_time, deserialize_time = res
                            batch_inputs, batch_labels = batch
                            total_fetch_time += fetch_time
                            total_transform_time += deserialize_time
                            cache_hit = True
                            batch_is_cached = True

                    if not cache_hit:
                        fetch_start = time.perf_counter()
                        batch_samples = self.s3_client.load_samples(samples)
                        total_fetch_time += time.perf_counter() - fetch_start
                        # Apply transforms in parallel
                        
                        transform_start = time.perf_counter()
                        results = list(executor.map(self.apply_transform, batch_samples))
                        batch_inputs, batch_labels = zip(*results)
                        batch_inputs = torch.stack(batch_inputs)
                        batch_labels = torch.tensor(batch_labels, dtype=torch.long)
                        total_transform_time += time.perf_counter() - transform_start

                        # Cache the batch if configured
                        if self.use_cache:
                            cache_insert_start = time.perf_counter()
                            cached_batch_after_miss = self.cache_client.put(batch_id, (batch_inputs, batch_labels))
                            total_cache_insert_time += cache_insert_start
                            batch_is_cached = True
                    # -----------------------------------------------------------------
                    total_time = time.perf_counter() - start_time
                    # Notify job manager that the batch is done
                    self.bf_client.acknowledge_batch(self.job_id, batch_id, batch_is_cached)


                    metrics = DataloadMetrics(
                        batch_id=batch_id,
                        fetch_time=total_fetch_time,
                        transform_time=total_transform_time,
                        cache_insert_time=total_cache_insert_time,
                        cache_hit=cache_hit,
                        cached_batch_after_miss=cached_batch_after_miss,
                        grpc_overhead=grpc_overhead,
                        total_time=total_time,
                    )
                    yield (batch_inputs, batch_labels), metrics
                    break

    # ---------------------------------------------------------------------
    # Cache-aware sample fetch (stub)
    # ---------------------------------------------------------------------
    def _load_or_fetch_from_cache(self, path: str):
        """
        Placeholder for cache-aware sample fetching logic.
        You could replace this with real cache / dataset IO logic.
        """
        return torch.zeros(3, 32, 32)  # dummy tensor

    # ---------------------------------------------------------------------
    # Cleanup
    # ---------------------------------------------------------------------
    def __del__(self):
     if getattr(self, "bf_client", None):
        self.bf_client.close()