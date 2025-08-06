from enum import Enum
from typing import Dict, List, Optional, Tuple, Any, Deque, Set

class BatchCacheStatus(Enum):
    CACHED = "CACHED"
    IN_PROGRESS = "IN_PROGRESS" # Being built or prefetched
    NOT_CACHED = "NOT_CACHED"

class Batch:
    def __init__(self, batch_id: str, sample_indices: List[int], samples: Optional[List[Any]] = None):
        self.batch_id = batch_id
        self.sample_indices = sample_indices
        self.cache_status: BatchCacheStatus = BatchCacheStatus.NOT_CACHED
        self.assigned_jobs: Set[str] = set()
        self.consumed_by: Set[str] = set()
        self.reuse_score: float = 0.0
        self.samples: Optional[List[Any]] = samples
        # self.lock = threading.Lock()  # Lock for thread-safe mutation

    def recompute_reuse_score(self, previous_bottleneck: float, 
                              current_bottleneck: float):
        """
        Recompute the reuse score based on previous and current job bottlenecks.
        Args:
            previous_bottleneck (Dict[str, float]): Previous job bottleneck scores.
            current_bottleneck (Dict[str, float]): Current job bottleneck scores.
        """
        # with self.lock:
        self.reuse_score = self.reuse_score - previous_bottleneck + current_bottleneck

    def update_reuse_score(self, job_bottleneck: Dict[str, float]):
        # with self.lock:
            active_job_ids = set(job_bottleneck.keys())
            future_jobs = (self.assigned_jobs - self.consumed_by).intersection(active_job_ids)
            self.reuse_score = sum(job_bottleneck.get(j, 0.0) for j in future_jobs)

    def mark_cached(self):
        # with self.lock:
            self.cache_status = BatchCacheStatus.CACHED

    def mark_in_progress(self):
        # with self.lock:
            self.cache_status = BatchCacheStatus.IN_PROGRESS

    def mark_not_cached(self):
        # with self.lock:
            self.cache_status = BatchCacheStatus.NOT_CACHED
    
    def predicted_reuse_score_after_consuming(self, job_bottleneck_score: float) -> float:
       # Compute the predicted reuse score after being consumed by a job
       return self.reuse_score - job_bottleneck_score

# -------- DATASET WITH PARTITIONING ----------