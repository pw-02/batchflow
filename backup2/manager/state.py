# manager/state.py

from typing import Dict, Set, Deque, List, Optional
from typing import Dict, Deque, Optional
from collections import deque


class BatchMetadata:
    def __init__(self, batch_id: str, sample_indices: List[int]):
        self.batch_id = batch_id
        self.indices = sample_indices
        self.assigned_jobs: Set[str] = set()   # Jobs that should process this batch
        self.consumed_jobs: Set[str] = set()   # Jobs that already processed this batch
        # self.reuse_score: float = 0.0
        self.location: Optional[str] = None
        self.is_ready: bool = False  # Whether this batch is ready to be consumed
        self.is_cached: bool = False
        self.cache_location: Optional[str] = None  # Whether this batch is cached
        self.in_progress = False  # Track if batch is being buil

    def reuse_score(self,  job_speeds: Dict[str, float]):
        jobs_pending = self.assigned_jobs - self.consumed_jobs
        return sum(job_speeds.get(j, 1.0) for j in jobs_pending) #+ age_tiebreaker
    
    def mark_assigned(self, job_id: str):
        self.assigned_jobs.add(job_id)

    def mark_consumed(self, job_id: str):
        self.consumed_jobs.add(job_id)
    
    # def update_reuse_score(self, job_speeds: Dict[str, float]):
    #     """Update reuse score based on jobs still needing this batch."""
    #     future_jobs = self.assigned_jobs - self.consumed_jobs
    #     # age_seconds = time.perf_counter() - self.created_time  # how old the batch is in seconds
    #     # age_tiebreaker = -age_seconds * 1e-6  # small negative number proportional to age
    #     self.reuse_score = sum(job_speeds.get(j, 1.0) for j in future_jobs) #+ age_tiebreaker
    
    @property
    def all_consumed(self):
        return self.assigned_jobs == self.consumed_jobs
    
    def update_reuse_score(self, job_speeds: Dict[str, float]):
        # job_speeds: job_id -> batches/sec
        future_jobs = self.assigned_jobs - self.consumed_jobs
        self.reuse_score = sum(job_speeds.get(j, 1.0) for j in future_jobs)


class JobState:
    def __init__(self, job_id, speed = 1.0, look_ahead_window: int = 2):
        self.job_id = job_id
        self.num_epoches_completed = -1
        self.consumed_batch_lists: Set[str] = set()  # e.g., "cifar10:3:17"
        self.status = "active"         # Could be 'active', 'done', etc.
        self.pending_batches: Deque[Batch] = deque()  #  # batch_ids left to do in this partition
        self.partitions_remaining_in_epoch: Set[str] = set()  # e.g., {"cifar10:3", "cifar10:4"}
        self.current_batch_list_key: Optional[str] = None
        # self.current_partition: Optional[str] = None
        self.consumed_batches: Set[str] = set()
        self.look_ahead_window: int = look_ahead_window  # Number of batches to look ahead for prefetching
        self.processing_speed: float = speed

    @property
    def bottleneck_score(self):
        # total = self.data_wait_time + self.compute_time
        # return self.data_wait_time / total if total > 0 else 0.0
        return 1/self.processing_speed
    
    def update_timings(self, data_wait, compute):
        self.data_wait_time = data_wait
        self.compute_time = compute


    
    def start_partition(self, batch_list):
        self.pending_batches = deque(batch_list)
    
    def mark_batch_consumed(self, batch_id: str):
        self.consumed_batches.add(batch_id)

    def __lt__(self, other):
        return self.processing_speed < other.processing_speed  # Compare based on speed

    
