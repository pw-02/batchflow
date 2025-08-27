import logging
import threading
import time
import heapq
from typing import Dict, List, Set, Tuple, Optional

from batchflow.core.batch import Batch, BatchCacheStatus
from batchflow.core.job import DLTrainingJob
from batchflow.core.cache_manager import CacheManager


class PrefetchManager:
    def __init__(self,
                 partition_epoch_batches: Dict[Tuple[int, int], List[Batch]],
                 batch_id_to_batch: Dict[str, Batch],
                 cache_manager: CacheManager,
                 jobs: Dict[str, DLTrainingJob],
                 logger: logging.Logger,
                 interval: float = 2.0):
        
        self.partition_epoch_batches = partition_epoch_batches
        self.batch_id_to_batch = batch_id_to_batch
        self.cache_manager: CacheManager = cache_manager
        self.jobs: Dict[str, DLTrainingJob] = jobs
        self.logger: logging.Logger = logger
        self.interval = interval

        self.prefetch_heap: List[Tuple[float, Batch]] = []   # (priority, Batch)
        self.heap_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.logger.info("🚀 Starting PrefetchManager thread...")
        self._thread.start()

    def stop(self):
        self.logger.info("🛑 Stopping PrefetchManager thread...")
        self._stop_event.set()
        self._thread.join()

    def _run(self):
        """Background loop that refreshes the prefetch queue."""
        while not self._stop_event.is_set():
            self.refresh_prefetch_queue()
            time.sleep(self.interval)

    def refresh_prefetch_queue(self):
        """Recompute which batches should be prefetched."""
        seen: Set[str] = set()
        candidates: List[Tuple[float, Batch]] = []

        for job in self.jobs.values():
            if job.is_active():
                for batch in job.pending_batches:
                    if batch.cache_status in {BatchCacheStatus.CACHED, BatchCacheStatus.IN_PROGRESS}:
                        continue
                    if batch.batch_id in seen:
                        continue
                    seen.add(batch.batch_id)

                    # higher score = higher priority, but heapq is min-heap
                    priority = -batch.benefit_score
                    candidates.append((priority, batch))

        with self.heap_lock:
            heapq.heapify(candidates)
            self.prefetch_heap = candidates

        if candidates:
            self.logger.debug(f"Prefetch queue updated with {len(candidates)} unique candidates.")

    def should_admit(self, batch: Batch) -> bool:
        """Decide if it's even worth scheduling a prefetch for this batch."""
        if not self.cache_manager.is_full():
            return True
        evict_id = self.cache_manager.policy.get_evict_candidate(incoming_score=batch.benefit_score)
        return evict_id is not None

    def assign_batch_to_worker(self, worker_id: str) -> Optional[Batch]:
        """Pop the next best batch from the prefetch queue and assign to a worker.
        Admission is checked here, but eviction is deferred until NotifyBatchIsCached.
        """
        with self.heap_lock:
            while self.prefetch_heap:
                _, batch = heapq.heappop(self.prefetch_heap)

                # skip if already cached or in progress
                if batch.cache_status in {BatchCacheStatus.CACHED, BatchCacheStatus.IN_PROGRESS}:
                    continue

                if not self.should_admit(batch):
                    self.logger.debug(
                        f"Prefetch skipped for {batch.batch_id} "
                        f"(score={batch.benefit_score:.3f}, low priority)."
                    )
                    continue

                batch.mark_caching_in_progress()
                self.logger.info(
                    f"Assigned batch {batch.batch_id} to worker {worker_id} for prefetching "
                    f"(score={batch.benefit_score:.3f})"
                )
                return batch

        self.logger.debug(f"No prefetch task available for worker {worker_id}.")
        return None
