from enum import Enum
from typing import List, Optional, Any, Set
import time
from threading import RLock


class BatchCacheStatus(Enum):
    CACHED = "CACHED"
    IN_PROGRESS = "IN_PROGRESS"
    NOT_CACHED = "NOT_CACHED"



class Batch:
    def __init__(self, batch_id: str, samples: List[Any]):
        self.batch_id = batch_id
        self.samples: List[Any] = samples

        # --- Cache metadata ---
        self.cache_status: BatchCacheStatus = BatchCacheStatus.NOT_CACHED
        self.jobs_remaining: Set[str] = set()  # job IDs that still need this batch
        self.next_expected_access: Optional[float] = None
        self.last_access_time: Optional[float] = None

        # --- Scheduling / benefit ---
        self.benefit_score: float = 0.0
        self.eviction_eligible: bool = False # can be evicted from cache?

        # --- Concurrency ---
        self._lock = RLock()

    # --------------------------
    # Cache status transitions
    # --------------------------
    def set_not_cached(self):
        with self._lock:
            self.cache_status = BatchCacheStatus.NOT_CACHED

    def set_cached(self):
        with self._lock:
            self.cache_status = BatchCacheStatus.CACHED

    def set_caching_in_progress(self):
        with self._lock:
            self.cache_status = BatchCacheStatus.IN_PROGRESS

    # --------------------------
    # Job tracking
    # --------------------------
    def add_job(self, job_id: str):
        """Register that this batch is needed by a job."""
        with self._lock:
            self.jobs_remaining.add(job_id)
            self.eviction_eligible = False  # new job => cannot evict yet


    def mark_job_done(self, job_id: str):
        """Mark that one job has finished with this batch."""
        with self._lock:
            self.jobs_remaining.discard(job_id)
            if not self.jobs_remaining:
                self.eviction_eligible = True

    # --------------------------
    # Access tracking
    # --------------------------
    def mark_accessed(self):
        """Mark that this batch was recently accessed (e.g., dispatched or prefetched)."""
        with self._lock:
            self.last_access_time = time.time()

    def update_benefit_score(self):
        """Recompute benefit score based on recency and number of remaining jobs."""
        with self._lock:
            recency = 0 if not self.last_access_time else (time.time() - self.last_access_time)
            # Example: decays with time, boosted by remaining job count
            self.benefit_score = 1.0 / (1 + recency) + 0.5 * len(self.jobs_remaining)


    # --------------------------
    # Getters (thread-safe)
    # --------------------------
    def get_cache_status(self) -> BatchCacheStatus:
        with self._lock:
            return self.cache_status

    def get_jobs_remaining(self) -> int:
        with self._lock:
            return len(self.jobs_remaining)

    def get_benefit_score(self) -> float:
        with self._lock:
            return self.benefit_score
        
    def get_jobs_remaining_count(self) -> int:
        with self._lock:
            return len(self.jobs_remaining)
