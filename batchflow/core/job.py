import threading
from enum import Enum
from typing import List, Optional, Tuple, Deque, Set
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from batchflow.core.batch import Batch, BatchCacheStatus


class JobStatus(str, Enum):
    ACTIVE = "ACTIVE"
    ENDED = "ENDED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"

class DLTrainingJob:
    def __init__(self, job_id: str):
        self.job_id = job_id
        self.status = JobStatus.ACTIVE
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None

        # Synchronization
        self.lock = threading.Lock()

        # Mini-batch tracking
        self.pending_batches: Deque[Batch] = deque()
        self.num_batches_processed: int = 0

        # Partition/epoch tracking
        self.current_epoch_partition: Optional[Tuple[int, int]] = None
        self.epoch_partitions_consumed: Set[Tuple[int, int]] = set()
        self.num_epochs_completed: int = 0
        self.partitions_assigned_in_current_epoch: Set[int] = set()

        # Categorized queues
        self.cached_batches: Deque[Batch] = deque()
        self.not_cached_batches: Deque[Batch] = deque()
        self.cache_in_progress_batches: Deque[Batch] = deque()
        self.currently_processing_batches: Set[str] = set()

        # Performance tracking
        self.request_rate: float = 1.0
        self.gpu_time_per_batch: float = 1.0
        self.recent_data_waits: Deque[float] = deque(maxlen=50)
        self.recent_gpu_times: Deque[float] = deque(maxlen=50)
        self.data_bottleneck_sensitivity_score: float = 1.0

    # --- Batch bookkeeping ---
    def add_pending_batch(self, batch: "Batch"):
        """Attach a batch to this job."""
        with self.lock:
            self.pending_batches.append(batch)
        batch.add_waiting_job(self)

    def enqueue_batch(self, batch: "Batch"):
        """Categorize batch into correct queue."""

        if batch.cache_status.name.lower() == "cached":
            if batch not in self.cached_batches:
                self.cached_batches.append(batch)
        elif batch.cache_status.name.lower() == "not_cached":
            if batch not in self.not_cached_batches:
                self.not_cached_batches.append(batch)
        elif batch.cache_status.name.lower() == "in_progress":
            if batch not in self.cache_in_progress_batches:
                self.cache_in_progress_batches.append(batch)

    def move_batch_to_queue(self, batch: "Batch", target: str):
        """Move a batch between categorized queues when its cache_status changes."""
      
        self.remove_from_all_queues(batch)
        if target.lower() == "cached":
            self.cached_batches.append(batch)
        elif target.lower() == "not_cached":
            self.not_cached_batches.append(batch)
        elif target.lower() == "in_progress":
            self.cache_in_progress_batches.append(batch)

    def remove_from_all_queues(self, batch: "Batch"):
        """Remove batch from all categorized queues."""
        for q in (self.cached_batches, self.not_cached_batches, self.cache_in_progress_batches):
            try:
                q.remove(batch)
            except ValueError:
                pass

    def mark_batch_consumed(self, batch: "Batch"):
        """Job has consumed this batch."""
        with self.lock:
            try:
                self.pending_batches.remove(batch)
            except ValueError:
                pass
            self.remove_from_all_queues(batch)
            self.currently_processing_batches.discard(batch.batch_id)
            self.num_batches_processed += 1

        batch.remove_waiting_job(self)

    # --- Performance bookkeeping ---
    def update_performance(self, wait_times: List[float], gpu_times: List[float]):
        with self.lock:
            self.recent_data_waits.extend(wait_times)
            self.recent_gpu_times.extend(gpu_times)

            total_wait = sum(self.recent_data_waits)
            total_gpu = sum(self.recent_gpu_times)
            total = total_wait + total_gpu

            self.data_bottleneck_sensitivity_score = 0.0 if total == 0 else total_wait / total

    # --- Partition bookkeeping ---
    def mark_partition_consumed(self):
        with self.lock:
            if self.current_epoch_partition:
                self.epoch_partitions_consumed.add(self.current_epoch_partition)
            self.current_epoch_partition = None

    def assign_partition(self, epoch: int, partition: int):
        with self.lock:
            self.current_epoch_partition = (epoch, partition)
            self.partitions_assigned_in_current_epoch.add(partition)

    def clear_pending_batches(self):
        with self.lock:
            self.pending_batches.clear()
            self.cached_batches.clear()
            self.not_cached_batches.clear()
            self.cache_in_progress_batches.clear()

    def set_current_epoch_partition(self, next_partition: Tuple[int, int]):
        with self.lock:
            self.current_epoch_partition = next_partition
            self.partitions_assigned_in_current_epoch.add(next_partition[1])

    def is_active(self) -> bool:
        return self.status == JobStatus.ACTIVE