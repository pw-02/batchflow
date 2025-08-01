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
    def __init__(self, job_id, data_bottleneck_score=1.0):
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
        self.data_bottleneck_score = data_bottleneck_score  # How much this job is bottlenecked by data
        # self.lock = threading.Lock()  # Per-job lock
        self.gpu_time_per_batch = 1.0  # Default GPU time per batch
        self.num_batches_processed = 0

        

    def update_data_bottleneck_score(self, new_score: float):
        """Update the data bottleneck score for this job."""
        # with self.lock:
        self.data_bottleneck_score = new_score
        # Optionally: recalculate reuse scores for batches if needed
        for batch in self.pending_batches:
            batch.update_reuse_score({self.job_id: self.data_bottleneck_score})
    
    def update_gpu_time_per_batch(self, new_time: float):
        """Update the GPU time per batch for this job."""
        # with self.lock:
        self.gpu_time_per_batch = new_time