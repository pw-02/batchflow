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


        # Mini-batch tracking
        self.pending_batches: Deque[Batch] = deque()
        self.num_batches_processed: int = 0

        # Partition/epoch tracking
        self.current_epoch_partition: Optional[Tuple[int, int]] = None
        self.epoch_partitions_consumed: Set[Tuple[int, int]] = set()
        self.num_epochs_completed: int = 0
        self.partitions_assigned_in_current_epoch: Set[int] = set()

        # Categorized queues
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
        self.pending_batches.append(batch)
        batch.add_waiting_job(self)

    def mark_batch_consumed(self, batch: "Batch"):
        """Job has consumed this batch."""
        # self.pending_batches.remove(batch)
        self.currently_processing_batches.discard(batch.batch_id)
        self.num_batches_processed += 1
        # batch.remove_waiting_job(self)
    
    def mark_batch_consumption_failed(self, batch: "Batch"):
        """Mark a batch as failed."""
        self.currently_processing_batches.discard(batch.batch_id)
        batch.remove_waiting_job(self)


    # --- Performance bookkeeping ---
    def update_performance(self, wait_times: List[float], gpu_times: List[float]):
        self.recent_data_waits.extend(wait_times)
        self.recent_gpu_times.extend(gpu_times)

        total_wait = sum(self.recent_data_waits)
        total_gpu = sum(self.recent_gpu_times)
        total = total_wait + total_gpu

        self.data_bottleneck_sensitivity_score = 0.0 if total == 0 else total_wait / total

    # --- Partition bookkeeping ---
    def mark_partition_consumed(self):
        if self.current_epoch_partition:
            self.epoch_partitions_consumed.add(self.current_epoch_partition)
        self.current_epoch_partition = None

    def assign_partition(self, epoch: int, partition: int):
        self.current_epoch_partition = (epoch, partition)
        self.partitions_assigned_in_current_epoch.add(partition)

    def clear_pending_batches(self):
        self.pending_batches.clear()

    # def set_current_epoch_partition(self, next_partition: Tuple[int, int]):
    #     self.current_epoch_partition = next_partition
    #     self.partitions_assigned_in_current_epoch.add(next_partition[1])

    def is_active(self) -> bool:
        return self.status == JobStatus.ACTIVE
    
    def average_data_wait(self) -> float:
        if len(self.recent_data_waits) == 0:
            return 0.0
        return sum(self.recent_data_waits) / len(self.recent_data_waits)
    
    def average_gpu_time(self) -> float:
        if len(self.recent_gpu_times) == 0:
            return 0.5
        return sum(self.recent_gpu_times) / len(self.recent_gpu_times)