from enum import Enum
from typing import Dict, List, Optional, Tuple, Any, Deque, Set
from collections import deque
from datetime import datetime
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
        self.pending_batches: Deque[Batch] = deque()
        self.current_partition_epoch: Optional[Tuple[int, int]] = None  # (epoch_id, partition_id)
        self.partition_epochs_consumed: Set[Tuple[int, int]] = set()  # (epoch_id, partition_id)
        self.partitions_assigned_in_current_epoch: Set[int] = set()
        self.num_epochs_completed: int = 0
        self.request_rate: float = 1.0  # Batches/sec
        # self.lock = threading.Lock()  # Per-job lock
        self.gpu_time_per_batch = 1.0  # Default GPU time per batch
        self.num_batches_processed = 0
        self.recent_data_waits = deque(maxlen=100)  # rolling window of last 100 data wait times
        self.recent_gpu_times = deque(maxlen=100)  # rolling window of last 100 GPU times
        self.data_bottleneck_sensitivity_score = 1.0  # Data bottleneck sensitivity score
    
    def compute_data_bottleneck_sensitivity_score(self):
        """Update the data bottleneck sensitivity score for this job."""
        total_wait = sum(self.recent_data_waits)
        total_gpu = sum(self.recent_gpu_times)
        total = total_wait + total_gpu
        if total == 0:
            # self.data_bottleneck_sensitivity_score = 0.0
            return 0.0
        # self.data_bottleneck_sensitivity_score = total_wait / total
        return total_wait / total
    
        # for batch in self.pending_batches:
        #     batch.update_reuse_score({self.job_id: self.data_bottleneck_sensitivity_score})

    def update_performance(self, wait_times: List[float], gpu_times: List[float]):
        """
        Update performance metrics for this job.
        Args:
            wait_for_data_time (float): Time GPU spent waiting for data (sec).
            gpu_time (float): Time GPU spent processing (sec).
        """
        self.recent_data_waits.extend(wait_times)
        self.recent_gpu_times.extend(gpu_times)
        previous_score = self.data_bottleneck_sensitivity_score
        self.data_bottleneck_sensitivity_score = self.compute_data_bottleneck_sensitivity_score()
        if previous_score != self.data_bottleneck_sensitivity_score:
            for batch in self.pending_batches:
                batch.recompute_reuse_score(previous_score, self.data_bottleneck_sensitivity_score)

    # def compute_data_bottleneck_sensitivity(self) -> float:
    #     total_wait = sum(self.recent_data_waits)
    #     total_gpu = sum(self.recent_gpu_times)
    #     total = total_wait + total_gpu
    #     if total == 0:
    #         return 0.0
    #     return total_wait / total