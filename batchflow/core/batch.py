from enum import Enum
from typing import List, Optional, Any, Set, TYPE_CHECKING
import time
if TYPE_CHECKING:
    from batchflow.core.job import DLTrainingJob as Job


class BatchCacheStatus(Enum):
    CACHED = "CACHED"
    IN_PROGRESS = "IN_PROGRESS" # Being built or prefetched
    NOT_CACHED = "NOT_CACHED"

class Batch:
    def __init__(self, batch_id: str, epoch: int, partition: int, sample_indices: List[int], samples: Optional[List[Any]] = None):
        self.batch_id = batch_id
        self.epoch = epoch
        self.partition = partition
        self.sample_indices = sample_indices
        self.samples: Optional[List[Any]] = samples
        self.cache_status: BatchCacheStatus = BatchCacheStatus.NOT_CACHED
        self.benefit_score: float = 0.0
         
        self.last_accessed: Optional[float] = None  # Unix timestamp
        self.waiting_jobs: Set[Job] = set()
        # self.consumed_jobs: Set[Job] = set()

    def mark_accessed(self):
        self.last_accessed = time.time()

    def mark_not_cached(self):
        self.cache_status = BatchCacheStatus.NOT_CACHED

    def mark_cached(self):
        self.cache_status = BatchCacheStatus.CACHED

    def mark_caching_in_progress(self):
         self.cache_status = BatchCacheStatus.IN_PROGRESS
        
    def add_waiting_job(self, job:"Job"):
        """Add a job that is waiting for this batch."""
        self.waiting_jobs.add(job)
        # self.compute_benefit_score()
    
    def remove_waiting_job(self, job:"Job"):
        """
        Mark the job as no longer waiting for this batch and re-calculate benefit score.
        This should be called when a job consumes the batch.
        """
        self.waiting_jobs.discard(job)
        # self.consumed_jobs.add(job)
        # self.compute_benefit_score()

    def _compute_benefit_score_from_jobs(self, jobs_to_include: Set["Job"]) -> float:
        """
        Internal helper to compute the benefit score from a given set of jobs.
        Skips jobs that no longer have this batch in their pending queue.
        """
        total_score = 0.0
        for job in jobs_to_include:
            # try:
            #     position = list(job.pending_batches).index(self)
            # except ValueError:
            #     continue  # skip job if batch is no longer in its queue

            # decay = 1.0 / (1 + position)
            decay = 1.0
            total_score += job.data_bottleneck_sensitivity_score * decay

        return total_score

    def compute_benefit_score(self) -> float:
        """
        Compute and update the benefit score of this batch based on assigned jobs.
        Removes jobs that no longer reference this batch.
        """
        # jobs_to_remove = {job for job in self.waiting_jobs if self not in job.pending_batches}
        # self.waiting_jobs -= jobs_to_remove
        # self.consumed_jobs |= jobs_to_remove  # update consumption status
      
        self.benefit_score = self._compute_benefit_score_from_jobs(self.waiting_jobs)
        return self.benefit_score

    
    def benefit_score_if_consumed_by_job(self, job:"Job") -> float:
        """
        Simulate the benefit score of this batch if the given job were to consume it.
        """
        remaining_jobs = self.waiting_jobs - {job}
        return self._compute_benefit_score_from_jobs(remaining_jobs)

