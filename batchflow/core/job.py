from enum import Enum
from threading import RLock
from typing import Optional, Tuple, Deque, Set
from collections import deque
from datetime import datetime, timezone

class JobStatus(str, Enum):
    ACTIVE = "ACTIVE"
    ENDED = "ENDED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"

class DLTrainingJob:
    def __init__(self, job_id: str, job_name: str = ""):
        self.id = job_id
        self.name = job_name
        self.status = JobStatus.ACTIVE
        self.start_time: Optional[datetime] = datetime.now(timezone.utc)
        self.end_time: Optional[datetime] = None

        # Counters
        self.num_batches_processed: int = 0

        # Mini-batch tracking (store batch IDs, not objects)
        self.pending_batches: Deque[str] = deque()
        self.currently_processing_batches: Set[str] = set()
        self.batches_acknowledged: Set[str] = set()

        # Partition / epoch tracking
        self.current_epoch_partition: Optional[Tuple[int, int]] = None
        self.epoch_partitions_consumed: Set[Tuple[int, int]] = set()
        self.num_epochs_completed: int = 0
        self.partitions_assigned_in_current_epoch: Set[int] = set()

        # NEW: workers attached to this logical job
        self.workers: Set[str] = set()

        # Thread safety
        self._lock = RLock()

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
            if batch_id in self.batches_acknowledged:
                return False  # idempotent
            self.batches_acknowledged.add(batch_id)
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
    
     # worker registration
    def register_worker(self, worker_id: str):
        with self._lock:
            self.workers.add(worker_id)
