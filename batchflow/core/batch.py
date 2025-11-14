from enum import Enum
from typing import Dict, List, Optional, Any, Set, Tuple
import time
from threading import RLock

import numpy as np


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

    def mark_job_done(self, job_id: str):
        """Mark that one job has finished with this batch."""
        with self._lock:
            self.jobs_remaining.discard(job_id)
            self.last_access_time = time.time()


    # # --------------------------
    # # Access tracking
    # # --------------------------
    # def mark_accessed(self):
    #     """Mark that this batch was recently accessed (e.g., dispatched or prefetched)."""
    #     with self._lock:
    #         self.last_access_time = time.time()

    # def update_benefit_score(self, job_scores: Dict[str, float]):
    #     """Recompute benefit score based on recency and number of remaining jobs."""
    #     with self._lock:
    #         recency = 0 if not self.last_access_time else (time.time() - self.last_access_time)
    #         # Example: decays with time, boosted by remaining job count
    #         job_score_sum = sum(job_scores.get(job_id, 0) for job_id in self.jobs_remaining)
    #         self.benefit_score = job_score_sum
    #         self.benefit_score = 0 / (1 + recency) + 1.0 * job_score_sum

    def update_benefit_score(self, job_scores: Dict[str, Tuple[float, int]]):
        """Recompute benefit score based on job priorities and positions."""
        total = 0.0

        with self._lock:
            for job_id, (priority, pos) in job_scores.items():
                if job_id not in self.jobs_remaining:
                    continue
                # Higher for high-priority and earlier-needed batches
                # contrib = priority * (1.0 / (pos + 1))
                contrib = priority * np.exp(-0.7 * pos) # exponential decay with position
                total += contrib
            self.benefit_score = total
        return total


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
