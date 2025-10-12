import logging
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
                 worker_clients: Dict[str, WorkerClient],
                 dataset: Dataset,
                 cache_manager: CacheManager,
                 jobs: Dict[str, DLTrainingJob],
                 logger: logging.Logger,
                 interval: float = 0.1,
                 lookahead: int = 8,
                 mode: str = "async"):
        """
        PrefetchManager dispatches prefetch requests to workers.

        Args:
            mode: "sync" → call PrefetchBatchSync, wait for PrefetchBatchResponse
                  "async" → call PrefetchBatchAsync, return Ack now and expect
                            PrefetchBatchResult callback later.
        """
        self.partition_epoch_batches = partition_epoch_batches
        self.batch_id_to_batch = batch_id_to_batch
        self.cache_manager = cache_manager
        self.jobs = jobs
        self.logger = logger
        self.worker_clients = worker_clients
        self.dataset = dataset
        self.interval = interval
        self.lookahead = lookahead
        self.mode = mode.lower()
        assert self.mode in ("sync", "async"), "mode must be 'sync' or 'async'"

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

        self._warmup_batches = 0
        self._prefetch_times: Deque[float] = deque(maxlen=50)

        # ThreadPool handles actual prefetch calls
        self.executor = ThreadPoolExecutor(max_workers=8)

    # ---------------- Lifecycle ----------------
    def start(self, warmup_batches: int = 0):
        self._warmup_batches = warmup_batches
        self.logger.info(f"Starting PrefetchManager in {self.mode.upper()} mode...")
        self._thread.start()

    def stop(self):
        self.logger.info("Stopping PrefetchManager thread...")
        self._stop_event.set()
        self._thread.join()
        self.executor.shutdown(wait=True)
        self.logger.info("PrefetchManager stopped")

    def _run(self):
        while not self._stop_event.is_set():
            try:
                self._dispatch_prefetch()
            except Exception as e:
                self.logger.error(f"Prefetch loop error: {e}", exc_info=True)
            time.sleep(self.interval)

    # ---------------- Dispatch ----------------
    def _dispatch_prefetch(self):
        """Try to push batches into free worker slots."""
        for worker_id, client in self.worker_clients.items():
            while client.has_capacity(for_training=True):
                client.assign_slot()
                batch = self._select_next_batch()
                if not batch:
                    client.release_slot()
                    return
                if not self.should_admit(batch):
                    self.logger.info(
                        f"[Prefetch] Skipping {batch.batch_id} (low score={batch.benefit_score:.3f})"
                    )
                    return

                batch.mark_caching_in_progress()
                self.logger.info(
                    f"[Prefetch] Assigning {batch.batch_id} → {worker_id} "
                    f"(score={batch.benefit_score:.3f})"
                )
                # Submit async prefetch to threadpool
                if self.mode == "async":
                    self._do_prefetch(client, worker_id, batch)
                else:
                    self.executor.submit(self._do_prefetch, client, worker_id, batch)

    # ---------------- Prefetch Execution ----------------
    def _do_prefetch(self, client: WorkerClient, worker_id: str, batch: Batch):
        start_time = time.perf_counter()
        try:
            if self.mode == "sync":
                # Worker returns PrefetchBatchResponse directly
                resp = client.prefetch_batch(
                    batch=batch,
                    dataset_prefix=self.dataset.path,
                    transform_pipeline=self.dataset.transform_pipeline_json,
                    use_compression=self.dataset.use_compression,
                    use_async=False,
                )
                if resp.cache_status == worker_pb2.CACHED:
                    batch.mark_cached()
                else:
                    batch.mark_not_cached()

                self._prefetch_times.append(time.perf_counter() - start_time)
                self.logger.info(
                    f"[Prefetch] Done {batch.batch_id} on {worker_id} "
                    f"({self._prefetch_times[-1]:.3f}s)"
                )
                client.release_slot()

            else:  # async mode
                ack = client.prefetch_batch(
                    batch=batch,
                    dataset_prefix=self.dataset.path,
                    transform_pipeline=self.dataset.transform_pipeline_json,
                    use_compression=self.dataset.use_compression,
                    use_async=True,
                )
                if ack.accepted:
                    batch.mark_caching_in_progress()
                    self.logger.info(
                        f"[Prefetch] {batch.batch_id} accepted by {worker_id} (async)"
                    )
                else:
                    batch.mark_not_cached()
                    client.release_slot()
                    self.logger.warning(
                        f"[Prefetch] {batch.batch_id} rejected by {worker_id}"
                    )

        except Exception as e:
            self._handle_failure(batch, client, worker_id, e)

    def _handle_failure(self, batch, client, worker_id, e: Exception):
        batch.mark_not_cached()
        client.release_slot()
        self.logger.error(f"Prefetch failed for {batch.batch_id} on {worker_id}: {e}", exc_info=True)

    # ---------------- Policy ----------------
    def _select_next_batch(self) -> Optional[Batch]:
        """Pick the next batch to prefetch.

        Priority:
        1. Active job pending batches (respect lookahead, unique by batch_id)
        2. Warmup batches (respect warmup lookahead, when no jobs are active)
        """
        candidates: Dict[str, Batch] = {}

        # 1. Job-driven prefetch
        for job in self.jobs.values():
            if job.is_active():
                for batch in list(job.pending_batches)[: self.lookahead]:
                    if batch.cache_status == BatchCacheStatus.NOT_CACHED:
                        candidates[batch.batch_id] = batch

        if candidates:
            return max(candidates.values(), key=lambda b: b.benefit_score)

        # 2. Warmup prefetch
        warm_candidates: Dict[str, Batch] = {}
        for (_, _), batches in self.partition_epoch_batches.items():
            for batch in batches[: self._warmup_batches]:
                if batch.cache_status not in (BatchCacheStatus.CACHED, BatchCacheStatus.IN_PROGRESS,):
                    warm_candidates[batch.batch_id] = batch

        if warm_candidates:
            return max(warm_candidates.values(), key=lambda b: b.benefit_score)
        return None

    def should_admit(self, batch: Batch) -> bool:
        """Admission control via CacheManager."""
        if not self.cache_manager.is_full():
            return True
        evict_id = self.cache_manager.policy.get_evict_candidate(
            incoming_score=batch.benefit_score
        )
        return evict_id is not None
