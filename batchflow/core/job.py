from enum import Enum
from threading import RLock
from typing import Optional, Tuple, Deque, Set
from collections import deque
from datetime import datetime, timezone
import math
from workloads.baselines.batchflow.meters import RollingAverageMeter

class JobStatus(str, Enum):
    ACTIVE = "ACTIVE"
    ENDED = "ENDED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"

class DLTrainingJob:
    def __init__(self, job_id: str, gpu_time_per_batch: float = 1.0, logger=None):
        self.id = job_id
        self.status = JobStatus.ACTIVE
        self.start_time: Optional[datetime] = datetime.now(timezone.utc)
        self.end_time: Optional[datetime] = None

        # Counters
        self.num_batches_processed: int = 0

        # Mini-batch tracking (store batch IDs, not objects)
        self.pending_batches: Deque[str] = deque()
        self.batches_in_progress: Set[str] = set()
        self.batches_ready: Set[str] = set()




        self.currently_processing_batches: Set[str] = set()

        # Partition / epoch tracking
        self.current_epoch_partition: Optional[Tuple[int, int]] = None
        self.epoch_partitions_consumed: Set[Tuple[int, int]] = set()
        self.num_epochs_completed: int = 0
        self.partitions_assigned_in_current_epoch: Set[int] = set()

        # Performance tracking
        self.gpu_times_per_batch = RollingAverageMeter("GPU Time (s)", window_size=50)
        self.data_stalls_on_cache_miss = RollingAverageMeter("Data Stall (cache miss)", window_size=50)
        self.data_stalls_on_cache_hit = RollingAverageMeter("Data Stall (cache hit)", window_size=50)
        self.cache_sensitivity_score: float = 1.0

        self.gpu_times_per_batch.update(gpu_time_per_batch)
        # self.required_prefetch_depth = self.compute_required_prefetch_depth(gpu_time_per_batch)

        self.required_prefetch_depth: int = 16  # Initial default value

        # Thread safety
        self._lock = RLock()

    def get_gpu_time_per_batch(self) -> float:
        with self._lock:
            if self.gpu_times_per_batch.count_window == 0:
                return 1.0 # Default value
            return self.gpu_times_per_batch.avg

    def get_data_stall_on_cache_hit(self) -> float:
        with self._lock:
            if self.data_stalls_on_cache_hit.count_window == 0:
                return 1.0 # Default value
            return self.data_stalls_on_cache_hit.avg

    def get_data_stall_on_cache_miss(self) -> float:
        with self._lock:
            if self.data_stalls_on_cache_miss.count_window == 0:
                return 1.0 # Default value
            return self.data_stalls_on_cache_miss.avg
        
    def compute_cache_sensitivity_score(self):
        with self._lock:
            hit_stall = self.get_data_stall_on_cache_hit()
            miss_stall = self.get_data_stall_on_cache_miss()

            if miss_stall <= 0:
                score = 0.0
            else:
                score = (miss_stall - hit_stall) / miss_stall
                score = max(0.0, min(score, 1.0))

            self.cache_sensitivity_score = score
            return score
        
    def compute_prefetch_depth_requirement(self):
        with self._lock:
            bacthes_per_second = 1.0 / self.get_gpu_time_per_batch()
            required_concurrency =  math.ceil(bacthes_per_second * self.get_data_stall_on_cache_miss())
            self.required_prefetch_depth = max(int(required_concurrency), 1)
            #add on a buffer of 1
            # self.required_prefetch_depth += 1
            # print(f"Computed required prefetch depth for {self.id}: {self.required_prefetch_depth}")
            
    
    def compute_required_prefetch_depth(self, batch_creation_time_on_cache_miss: float):
        with self._lock:
            bacthes_per_second = 1.0 / self.get_gpu_time_per_batch()
            required_concurrency =  math.ceil(bacthes_per_second * batch_creation_time_on_cache_miss)
            return max(int(required_concurrency), 1)
            self.required_prefetch_depth = max(int(required_concurrency), 1)
            return self.required_prefetch_depth
        



    # --- Batch bookkeeping ---
    def add_pending_batch(self, batch_id: str):
        """Attach a batch ID to this job."""
        with self._lock:
            self.pending_batches.append(batch_id)

    def mark_batch_started(self, batch_id: str):
        """Mark batch as in progress."""
        with self._lock:
            self.currently_processing_batches.add(batch_id)

    def mark_batch_completed(self, batch_id: str):
        """Job has completed this batch."""
        with self._lock:
            self.currently_processing_batches.discard(batch_id)
            self.num_batches_processed += 1
            return True

    # --- Partition bookkeeping ---
    def mark_partition_consumed(self):
        with self._lock:
            if self.current_epoch_partition:
                self.epoch_partitions_consumed.add(self.current_epoch_partition)
                self.current_epoch_partition = None

    def assign_partition(self, epoch: int, partition: int):
        with self._lock:
            self.current_epoch_partition = (epoch, partition)
            self.partitions_assigned_in_current_epoch.add(partition)

    # --- Lifecycle ---
    def is_active(self) -> bool:
        return self.status == JobStatus.ACTIVE
    
    def update_performance_metrics(self, gpu_time: float, data_stall: float, was_cache_hit: bool):
        with self._lock:
            self.gpu_times_per_batch.update(gpu_time)
            if was_cache_hit:
                self.data_stalls_on_cache_hit.update(data_stall)
            else:
                self.data_stalls_on_cache_miss.update(data_stall)
            self.compute_cache_sensitivity_score()
            self.compute_prefetch_depth_requirement()
 