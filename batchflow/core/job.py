from enum import Enum
from typing import List, Optional, Tuple, Deque, Set
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from batchflow.core.batch import Batch


class JobStatus(str, Enum):
    ACTIVE = "ACTIVE"
    ENDED = "ENDED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"

# -------- JOB CLASS ----------

class DLTrainingJob:
    def __init__(self, job_id):
        self.job_id = job_id
        self.status = JobStatus.ACTIVE
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None

        # Mini-batch tracking
        self.pending_batches: Deque[Batch] = deque()
        self.num_batches_processed: int = 0

        # Partition/epoch tracking
        self.current_epoch_partition: Optional[Tuple[int, int]] = None  # (epoch_id, partition_id)
        self.epoch_partitions_consumed: Set[Tuple[int, int]] = set()  # (epoch_id, partition_id)
        self.num_epochs_completed: int = 0
        self.partitions_assigned_in_current_epoch: Set[int] = set()     # Track which partitions in current epoch have been assigned

        # Performance tracking
        self.request_rate: float = 1.0  # Batches/sec (could be dynamically adjusted)
        self.gpu_time_per_batch: float = 1.0  # Default fallback
        self.recent_data_waits: Deque[float] = deque(maxlen=50)
        self.recent_gpu_times: Deque[float] = deque(maxlen=50)
        self.data_bottleneck_sensitivity_score: float = 1.0
        self.in_progress_batches: Set[str] = set()  # Batches currently being processed

    def mark_batch_consumed(self, batch: "Batch"):
        """Mark a batch as consumed by this job."""        
        # Update pending batches
        # self.pending_batches = deque([b for b in self.pending_batches if b.batch_id != batch_id])
        self.pending_batches.remove(batch)
        self.in_progress_batches.discard(batch.batch_id)  # Remove from in-progress set
        self.num_batches_processed += 1


    def update_performance(self, wait_times: List[float], gpu_times: List[float]):
        """Update rolling stats and recompute bottleneck sensitivity score."""
        self.recent_data_waits.extend(wait_times)
        self.recent_gpu_times.extend(gpu_times)

        total_wait = sum(self.recent_data_waits)
        total_gpu = sum(self.recent_gpu_times)
        total = total_wait + total_gpu

        new_score = 0.0 if total == 0 else total_wait / total
        if new_score != self.data_bottleneck_sensitivity_score:
            self.data_bottleneck_sensitivity_score = new_score
            # for batch in self.pending_batches:
                #batch.compute_benefit_score()  # You can implement this inside `Batch`

    def mark_partition_consumed(self):
        """Record a partition as consumed by this job."""
        self.epoch_partitions_consumed.add(self.current_epoch_partition)
        self.current_epoch_partition = None
    
    def assign_partition(self, epoch: int, partition: int):
        """Track a new partition being assigned to this job."""
        self.current_epoch_partition = (epoch, partition)
        self.partitions_assigned_in_current_epoch.add(partition)

    def clear_pending_batches(self):
        """Remove all remaining pending batches (e.g. when switching epochs)."""
        self.pending_batches.clear()

    def set_current_epoch_partition(self, next_partition: Tuple[int, int]):
        """Set the current epoch and partition for this job."""
        epoch, partition = next_partition
        self.current_epoch_partition = next_partition
        self.partitions_assigned_in_current_epoch.add(partition)

    def is_active(self) -> bool:
        return self.status == JobStatus.ACTIVE