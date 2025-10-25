from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import os
import time
from typing import List
import torch
from torch.utils.data import IterableDataset
import grpc
from google.protobuf.json_format import MessageToDict
from batchflow.client.client import BatchFlowClient  # your gRPC wrapper
from batchflow.client.transforms import build_torch_transform_from_json  # placeholder for any transforms
from batchflow.client.cache_utils import CacheClient  # placeholder for cache client
from batchflow.client.disk_loader_factory import S3Loader  # placeholder for data loader
from batchflow.client.s3_loader_factory import ImageFolderS3Loader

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

    def __init__(self, server_address: str, dataset_details: dict, job_id: str, dataset_name: str, logger: logging.Logger):
        super().__init__()
        self.server_address = server_address
        # self.dataset_details = dataset_details
        self.job_id = job_id
        self.dataset_name = dataset_name
        self.logger = logger
        self.use_compression = dataset_details.get('use_compression', False)
        self.transform_pipeline_json = dataset_details.get('transformPipeline', 0)  # placeholder for any transforms
        self.batchs_per_epoch = dataset_details.get('numBatches', 0)
        self.shuffled = dataset_details.get('shuffle')
        self.root_path = dataset_details.get('path')
        self.batch_size = dataset_details.get('batchSize')
        self.num_samples = dataset_details.get('numSamples')
        self.num_classes = dataset_details.get('numClasses')

        #verify transform pipeline
        self.transform = build_torch_transform_from_json(self.transform_pipeline_json)
        self.s3_loader = ImageFolderS3Loader(dataset_location=self.root_path)

        # runtime state
        self.bf_client: BatchFlowClient | None = None
        self.cache_client: CacheClient | None = None
        self.cache_host = None
        self.cache_port = None
        self.cache_dir = None # placeholder for disk cache path

    # ---------------------------------------------------------------------
    # Factory constructor to abstract job creation & dataset info
    # ---------------------------------------------------------------------
    @classmethod
    def from_server(cls, server_address: str, dataset_name: str, logger: logging.Logger):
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
        logger.info(f"[BatchFlowIterableDataset] Created job '{dataset_name}' (id={job_id})")
        client.close()
        return cls(
            server_address=server_address,
            dataset_details=dataset_details,
            job_id=job_id,
            dataset_name=dataset_name,
            logger=logger
        )

    # ---------------------------------------------------------------------
    # Internal: create or reuse gRPC client per worker process
    # ---------------------------------------------------------------------
    def _ensure_bf_client(self):
        if self.bf_client is None:
            self.bf_client = BatchFlowClient(self.server_address)
        return self.bf_client
    
    def _ensure_cache_client(self, cache_host: str, cache_port: int):
        if cache_host is None or cache_port is None:
            return None
        
        if self.cache_client is None or self.cache_host != cache_host or self.cache_port != cache_port:
            # Placeholder for real cache client initialization
            self.cache_client = CacheClient(redis_host=self.cache_host, 
                                            redis_port=self.cache_port,
                                            cache_dir=self.cache_dir,
                                            use_compression=self.use_compression,
                                            logger=self.logger)
        return self.cache_client

    def parse_samples(self, samples) -> List[tuple]:
        """Convert proto Sample messages -> list of (uri, int(label))."""
        parsed = []
        for s in samples:
            try:
                parsed.append((s.uri, int(s.label)))
            except ValueError:
                parsed.append((s.uri, -1))  # fallback
        return parsed


    def apply_transform(self, pair):
        img, label = pair
        return self.transform(img), label
    # -----------------------------------------------------------------
    # IterableDataset interface
    # ---------------------------------------------------------------------
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        self._ensure_bf_client()
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
            while True:
                grpc_overhead = 0.0
                cache_hit = False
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
                cache_status = response.batch.cache_status
                cache_host = response.cache_endpoint.host
                cache_port = response.cache_endpoint.port
                self._ensure_cache_client(cache_host, cache_port)

                blob, fetch_time, deserialize_time = self.cache_client.get(batch_id)
                total_fetch_time += fetch_time
                total_transform_time += deserialize_time
                if blob:
                    cache_hit = True
                    batch_inputs, batch_labels = blob
                else:
                    fetch_start = time.perf_counter()
                    batch_samples = self.s3_loader.load_samples(samples)
                    fetch_time += time.perf_counter() - fetch_start
                    # Apply transforms in parallel
                    
                    transform_start = time.perf_counter()
                    results = list(executor.map(self.apply_transform, batch_samples))
                    batch_inputs, batch_labels = zip(*results)
                    batch_inputs = torch.stack(batch_inputs)
                    batch_labels = torch.tensor(batch_labels, dtype=torch.long)
                    total_transform_time += time.perf_counter() - transform_start

                    # Cache the batch if configured
                    cache_insert_time = 0.0
                    if self.cache_client:
                        cached_batch_after_miss = self.cache_client.put(batch_id, (batch_inputs, batch_labels))
                        total_cache_insert_time += cache_insert_time
                # -----------------------------------------------------------------
                total_time = time.perf_counter() - start_time
                # Notify job manager that the batch is done
                # self.bf_client.acknowledge_batch(self.job_id, batch.batch_id)
                metrics = DataloadMetrics(
                    batch_id=batch_id,
                    fetch_time=fetch_time,
                    transform_time=total_transform_time,
                    cache_insert_time=total_cache_insert_time,
                    cache_hit=cache_hit,
                    cached_batch_after_miss=cached_batch_after_miss,
                    grpc_overhead=grpc_overhead,
                    total_time=total_time,
                )

                yield (batch_inputs, batch_labels), metrics


    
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

