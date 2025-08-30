from enum import Enum
from typing import List, Optional, Any, Set, TYPE_CHECKING
import time
import threading
from batchflow.core.job import DLTrainingJob

if TYPE_CHECKING:
    from batchflow.core.job import DLTrainingJob

# ----------------------------
# Batch Cache Status
# ----------------------------
class BatchCacheStatus(Enum):
    CACHED = "CACHED"
    IN_PROGRESS = "IN_PROGRESS"
    NOT_CACHED = "NOT_CACHED"


# ----------------------------
# Batch
# ----------------------------
class Batch:
    def __init__(self, batch_id: str, epoch: int, partition: int,
                 sample_indices: List[int], samples: Optional[List[Any]] = None):
        self.batch_id = batch_id
        self.epoch = epoch
        self.partition = partition
        self.sample_indices = sample_indices
        self.samples: Optional[List[Any]] = samples

        # Cache status tracking
        self.cache_status: BatchCacheStatus = BatchCacheStatus.NOT_CACHED
        self.cache_status_changed_at: float = time.time()

        # Benefit scoring
        self.benefit_score: float = 0.0
        self.waiting_jobs: Set[DLTrainingJob] = set()

        # Access info
        self.last_accessed: Optional[float] = None

        # Fine-grained lock
        self.lock = threading.Lock()

    # --- Cache status transitions ---
    def mark_not_cached(self):
        with self.lock:
            self.cache_status = BatchCacheStatus.NOT_CACHED
            self.cache_status_changed_at = time.time()
            for job in list(self.waiting_jobs):
                with job.lock:
                    job.move_batch_to_queue(self, target="not_cached")

    def mark_cached(self):
        with self.lock:
            self.cache_status = BatchCacheStatus.CACHED
            self.cache_status_changed_at = time.time()
            for job in list(self.waiting_jobs):
                with job.lock:
                    job.move_batch_to_queue(self, target="cached")

    def mark_caching_in_progress(self):
        with self.lock:
            self.cache_status = BatchCacheStatus.IN_PROGRESS
            self.cache_status_changed_at = time.time()
            for job in list(self.waiting_jobs):
                with job.lock:
                    job.move_batch_to_queue(self, target="in_progress")

    def mark_accessed(self):
        with self.lock:
            self.last_accessed = time.time()

    # --- Waiting job management ---
    def add_waiting_job(self, job: DLTrainingJob):
        with self.lock:
            self.waiting_jobs.add(job)
        with job.lock:
            job.enqueue_batch(self)
        self.compute_benefit_score()

    def remove_waiting_job(self, job: DLTrainingJob):
        with self.lock:
            self.waiting_jobs.discard(job)
        self.compute_benefit_score()

    # --- Benefit scoring ---
    def _compute_benefit_score_from_jobs(self, jobs_to_include: Set[DLTrainingJob]) -> float:
        return sum(job.data_bottleneck_sensitivity_score for job in jobs_to_include)

    def compute_benefit_score(self) -> float:
        with self.lock:
            self.benefit_score = self._compute_benefit_score_from_jobs(self.waiting_jobs)
            return self.benefit_score

    def benefit_score_if_consumed_by_job(self, job: DLTrainingJob) -> float:
        with self.lock:
            return self._compute_benefit_score_from_jobs(self.waiting_jobs - {job})

    # --- Eviction helpers ---
    def age(self) -> float:
        return time.time() - (self.last_accessed or time.time())

    def cache_residency_time(self) -> float:
        return time.time() - self.cache_status_changed_at

    def __repr__(self):
        return (f"Batch(id={self.batch_id}, status={self.cache_status.name}, "
                f"score={self.benefit_score:.3f}, waiting_jobs={len(self.waiting_jobs)})")