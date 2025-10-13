import logging
import math
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple, Optional, Deque

from batchflow.client.worker_client import WorkerClient
from batchflow.core.batch import Batch, BatchCacheStatus
from batchflow.core.dataset import Dataset
from batchflow.core.job import DLTrainingJob
from batchflow.core.cache_manager import CacheManager
from batchflow.protos import worker_pb2
from google.protobuf.any_pb2 import Any


class PrefetchManager:
    def __init__(self,
                 partition_epoch_batches: Dict[Tuple[int, int], List[Batch]],
                 batch_id_to_batch: Dict[str, Batch],
                 dataset: Dataset,
                 cache_manager: CacheManager,
                 jobs: Dict[str, DLTrainingJob],
                 logger: logging.Logger,
                 interval: float = 2,
                 ):

        self.partition_epoch_batches = partition_epoch_batches
        self.batch_id_to_batch = batch_id_to_batch
        self.cache_manager = cache_manager
        self.jobs = jobs
        self.logger: logging.Logger = logger
        self.dataset = dataset
        self.interval = interval
        # self.lookahead = lookahead
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._warmup_batches = 0
        self._prefetch_times: Deque[float] = deque(maxlen=50)
        # ThreadPool handles actual prefetch calls
        self.prefetch_queue = queue.Queue()  # shared batch queue
        self.in_flight = set()
        self.lock = threading.Lock()



    # ---------------- Lifecycle ----------------
    def start(self, warmup_batches: int = 0):
        self._warmup_batches = warmup_batches
        self.logger.info(f"Starting Prefetcher...")
        self._thread.start()

    def stop(self):
        self.logger.info("Stopping Prefetcher thread...")
        self._stop_event.set()
        self._thread.join()
        self.executor.shutdown(wait=True)
        self.logger.info("Prefetcher stopped")

    def average_prefetch_time(self) -> float:
        if not self._prefetch_times:
            return 3.5  # default to 3.5s if no dataoints
        return sum(self._prefetch_times) / len(self._prefetch_times)
        


    def _scheduler_loop(self):
     while not self._stop_event.is_set():
        # with self.lock:
            queued_ids = {entry[0] for entry in list(self.prefetch_queue.queue)}
            inflight_ids = set(self.in_flight)

            for job in self.jobs.values():
                if not job.is_active():
                    continue

                avg_gpu_time = max(job.average_gpu_time(), 1e-3)
                max_batches_per_second = 1.0 / avg_gpu_time
                target_concurrency = max(
                    1,
                    math.ceil(max_batches_per_second * self.average_prefetch_time())
                )

                total_queued_or_inflight = 0
                for batch in job.pending_batches:
                    bid = batch.batch_id
                    key = (job.job_id, bid)

                    if batch.assigned_workers is not None and job.job_id in batch.assigned_workers:
                        continue  # already assigned to this job

                    if key in inflight_ids or key in queued_ids:
                        total_queued_or_inflight += 1
                    else:
                        queue_entry = (
                            key,
                            batch,
                            self.dataset.path,
                            self.dataset.transform_pipeline_json,
                            self.dataset.use_compression,
                            job.job_id,
                        )
                        self.prefetch_queue.put(queue_entry)
                        queued_ids.add(key)
                        total_queued_or_inflight += 1

                    if total_queued_or_inflight >= target_concurrency:
                        break

                self.logger.info(
                    f"[{job.job_id}] target={target_concurrency}, "
                    f"active={total_queued_or_inflight}, "
                    f"queued={len(queued_ids)}, "
                    f"inflight={len(inflight_ids)}"
                )

            time.sleep(self.interval)



    def get_next_batch_for_prefetch_worker(self, worker_id: str) -> Optional[Tuple[str, str]]:
        try:
            key, batch, dataset_prefix, transform_pipeline, use_compression, job_id = self.prefetch_queue.get(timeout=1.0)
            batch.set_worker_assigned(job_id, worker_id)
            self.in_flight.add(key)
            return batch, dataset_prefix, transform_pipeline, use_compression, job_id
        except queue.Empty:
            return None, None, None, None, None
    


    def should_admit(self, batch: Batch) -> bool:
        """Admission control via CacheManager."""
        if not self.cache_manager.is_full():
            return True
        evict_id = self.cache_manager.policy.get_evict_candidate(
            incoming_score=batch.benefit_score
        )
        return evict_id is not None













