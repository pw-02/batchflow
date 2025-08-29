import itertools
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
                 interval: float = 0.1):
        
        self.partition_epoch_batches: Dict[Tuple[int, int], List[Batch]] = partition_epoch_batches
        self.batch_id_to_batch = batch_id_to_batch
        self.cache_manager: CacheManager = cache_manager
        self.jobs: Dict[str, DLTrainingJob] = jobs
        self.logger: logging.Logger = logger
        self.interval = interval

        self.prefetch_heap: List[Tuple[float, Batch]] = []   # (priority, Batch)
        self.heap_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self, warmup_batches: int = 5):
        self.logger.info("Starting PrefetchManager thread...")
        self.seed_prefetch_queue(warmup_batches)
        self._thread.start()

    def stop(self):
        self.logger.info("Stopping PrefetchManager thread...")
        self._stop_event.set()
        self._thread.join()

    def _run(self):
        """Background loop that refreshes the prefetch queue."""
        while not self._stop_event.is_set():
            self.refresh_prefetch_queue()
            time.sleep(self.interval)


    def seed_prefetch_queue(self, count):
        self.logger.info(f"Seeding prefetch queue with {count} batches.")
        seeded = 0
        for (epoch_id, partition_id), batches in self.partition_epoch_batches.items():
            for batch in batches:
                if batch.cache_status == BatchCacheStatus.NOT_CACHED:
                    heapq.heappush(self.prefetch_heap, (-batch.benefit_score, batch.batch_id, batch))
                    seeded += 1
                    if seeded >= count:
                        return
    
    def refresh_prefetch_queue(self, lookahead: int = 100):
        """Recompute which batches should be prefetched, up to `lookahead` per job."""
        seen: Set[str] = set()
        candidates: List[Tuple[float, str, Batch]] = []

        if not self.jobs:
            return

        for job in self.jobs.values():
            if job.is_active():
                # Only consider the first `lookahead` pending batches
                # for batch in job.pending_batches[:lookahead]:
                for batch in itertools.islice(job.pending_batches, lookahead):

                    if batch.cache_status in {BatchCacheStatus.CACHED, BatchCacheStatus.IN_PROGRESS}:
                        continue
                    if batch.batch_id in seen:
                        continue

                    seen.add(batch.batch_id)
                    priority = -batch.benefit_score  # negative for max-heap behavior
                    candidates.append((priority, batch.batch_id, batch))

        with self.heap_lock:
            heapq.heapify(candidates)
            self.prefetch_heap = candidates

        if candidates:
            self.logger.debug(
                f"Prefetch queue updated with {len(candidates)} candidates (lookahead={lookahead})."
            )


    # def refresh_prefetch_queue(self):
    #     """Recompute which batches should be prefetched."""
    #     seen: Set[str] = set()
    #     candidates: List[Tuple[float, Batch]] = []
    #     if len(self.jobs) == 0:
    #         return
    #     for job in self.jobs.values():
    #         if job.is_active():
    #             for batch in job.pending_batches:
    #                 if batch.cache_status in {BatchCacheStatus.CACHED, BatchCacheStatus.IN_PROGRESS}:
    #                     continue
    #                 if batch.batch_id in seen:
    #                     continue
    #                 seen.add(batch.batch_id)

    #                 # higher score = higher priority, but heapq is min-heap
    #                 priority = -batch.benefit_score
    #                 candidates.append((priority,batch.batch_id, batch))

    #     with self.heap_lock:
    #         heapq.heapify(candidates)
    #         self.prefetch_heap = candidates

    #     if candidates:
    #         self.logger.debug(f"Prefetch queue updated with {len(candidates)} unique candidates.")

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
                _, _, batch = heapq.heappop(self.prefetch_heap)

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
