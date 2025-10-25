import logging
import random
import redis
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Set
from batchflow.core.cache_manager import CacheManager
from batchflow.core.dataset import Dataset
from batchflow.core.batch import Batch, BatchCacheStatus
from batchflow.core.job import DLTrainingJob, JobStatus
from batchflow.core.args import CacheConfig, DatasetConfig
from batchflow.simulation.simulated_dataset import BatchFlowSimulatedDataset
from batchflow.simulation.simulated_cache import SimulatedCache
from batchflow.core.prefetch_manager import PrefetchManager
from batchflow.core.utils import DebugLock
import time
from threading import RLock  # RLock allows re-entrant acquisition safely


# -------- BATCH MANAGER ----------
class BatchManager:
    def __init__(self, 
                 logger, 
                 dataset_cfg: Optional[DatasetConfig] = None,
                 cache_cfg: Optional[CacheConfig] = None,
                 simulated_cache: SimulatedCache = None,
                 simulated_dataset: BatchFlowSimulatedDataset = None):
        """Initialize BatchManager with dataset and cache configurations."""    
        self._jobs_lock = DebugLock("jobs_lock", logger)
        self._batches_lock = DebugLock("batches_lock", logger)

        self.logger: logging.Logger = logger
        self.jobs: Dict[str, DLTrainingJob] = {}
        self.batch_id_to_batch: Dict[str, Batch] = {}
        self.latest_epoch_id = -1
        self.partitioned_epoch_batches: Dict[Tuple[int, int], List[Batch]] = {}
       
        # Dataset setup
        if dataset_cfg is None and simulated_dataset is not None:
            self.dataset = simulated_dataset
            self.logger.info("Using simulated dataset")
        else:
            self.dataset = Dataset(
                name=dataset_cfg.name,
                path=dataset_cfg.path,
                batch_size=dataset_cfg.batch_size,
                num_partitions=dataset_cfg.num_partitions,
                shuffle=dataset_cfg.shuffle,
                drop_last=dataset_cfg.drop_last,
                transform_pipeline=dataset_cfg.transform_pipeline,
                trim_to_batches=dataset_cfg.trim_to_batches,
                use_compression=dataset_cfg.use_compression,
                logger=self.logger
            )

        self.logger.info(f"BatchManager initialized with dataset {self.dataset.name}({self.dataset.path})")
         # Create initial batches for the first epoch
        self._sample_batches_for_epoch()

    def _sample_batches_for_epoch(self):
        self.latest_epoch_id += 1
        epoch_id = self.latest_epoch_id
        self.logger.info(f"Sampling batches for epoch {epoch_id}")

        new_batch_map: Dict[str, Batch] = {}
        new_partition_map: Dict[Tuple[int, int], List[Batch]] = {}
        epoch_batch_idx = 0

        for partition_id, indices in enumerate(self.dataset.partitions):
            idxs = list(indices)
            if self.dataset.shuffle:
                random.shuffle(idxs)

            if self.dataset.drop_last:
                num_batches = len(idxs) // self.dataset.batch_size
            else:
                num_batches = (len(idxs) + self.dataset.batch_size - 1) // self.dataset.batch_size

            part_batches: List[Batch] = []
            for part_batch_idx in range(num_batches):
                start = part_batch_idx * self.dataset.batch_size
                batch_indices = idxs[start:start + self.dataset.batch_size]
                if not batch_indices:
                    continue
                if self.dataset.drop_last and len(batch_indices) < self.dataset.batch_size:
                    continue

                batch_id = f"e{epoch_id}_p{partition_id}_b{epoch_batch_idx}"
                samples = self.dataset.get_samples(batch_indices)
                b = Batch(batch_id, samples)
                new_batch_map[batch_id] = b
                part_batches.append(b)
                epoch_batch_idx += 1

            new_partition_map[(epoch_id, partition_id)] = part_batches

        # Publish atomically
        with self._batches_lock:
            self.batch_id_to_batch.update(new_batch_map)
            for k, v in new_partition_map.items():
                self.partitioned_epoch_batches[k] = v


    # -------- Job Management --------
    def register_job(self, job_name) -> str:
        with self._jobs_lock:
            job_id = f"job_{len(self.jobs) + 1}"
            self.jobs[job_id] = DLTrainingJob(job_id=job_id, job_name=job_name)
            return job_id
    
    def attach_worker(self, job_name: str, worker_id: str) -> Optional[str]:
        """Attach a worker to an existing logical job by name."""
        with self._jobs_lock:
            for jid, job in self.jobs.items():
                if job.name == job_name:
                    job.register_worker(worker_id)
                    return jid
            return None  # job name not found
        

    def _select_next_partition_for_job(self, job: DLTrainingJob) -> Tuple[int, int]:
        """
        Pick the next (epoch_id, partition_id) for this job.
        Ensures each job covers all partitions in each epoch exactly once,
        then moves to a new epoch.
        """
        with self._jobs_lock:
            # Step 1: Identify partitions not yet assigned this epoch
            unassigned = set(range(self.dataset.num_partitions)) - job.partitions_assigned_in_current_epoch

            # Step 2: If job has used all partitions, start a new epoch
            if not unassigned:
                job.partitions_assigned_in_current_epoch.clear()
                job.num_epochs_completed += 1
                unassigned = set(range(self.dataset.num_partitions))

        # Step 3: Collect all candidate (epoch, partition) pairs
        with self._batches_lock:
            candidates: List[Tuple[int, int]] = []
            for (epoch_id, partition_id), _ in self.partitioned_epoch_batches.items():
                if partition_id in unassigned and (epoch_id, partition_id) not in job.epoch_partitions_consumed:
                    candidates.append((epoch_id, partition_id))

            # If no candidates, we’ve exhausted available batches — create a new epoch and retry
            if not candidates:
                self._sample_batches_for_epoch()
                # recursive call, safe because it will find the new epoch’s partitions
                return self._select_next_partition_for_job(job)

        # Step 4: Pick the best candidate
        # Option A (simple): round-robin / first available
        return sorted(candidates, key=lambda x: (x[0], x[1]))[0]

        # Option B (better): cache-aware scoring
        def score_partition(pair: Tuple[int, int]) -> float:
            epoch_id, partition_id = pair
            with self._batches_lock:
                batches = self.partitioned_epoch_batches.get(pair, [])
                cached = sum(1 for b in batches if b.get_cache_status() == BatchCacheStatus.CACHED)
            # Favor more cached batches; newer epochs break ties
            return cached + epoch_id * 0.01

        best_pair = max(candidates, key=score_partition)

        # Step 5: Mark it assigned for this job
        with self._jobs_lock:
            job.assign_partition(epoch=best_pair[0], partition=best_pair[1])

        self.logger.debug(f"Job {job.id} assigned to partition {best_pair} (epoch={best_pair[0]})")
        return best_pair

    def select_batch_for_job(self, job_id: str) -> Optional[Batch]:
        """Select and return the next batch object for a given job."""

        # Step 1: Lookup the job (protected by global jobs lock)
        with self._jobs_lock:
            job = self.jobs.get(job_id)
        if not job:
            self.logger.warning(f"select_batch_for_job: Job {job_id} not found")
            return None

        # Step 2: Check if the job’s pending queue is empty
        with job._lock:
            needs_refill = not job.pending_batches

        # Step 3: If empty, assign a new partition and refill queue
        if needs_refill:
            next_epoch_partition = self._select_next_partition_for_job(job)
            epoch_id, partition_id = next_epoch_partition

            # Assign partition (DLTrainingJob handles locking internally)
            job.assign_partition(epoch=epoch_id, partition=partition_id)

            # Load that partition's batches
            with self._batches_lock:
                part_batches = self.partitioned_epoch_batches.get((epoch_id, partition_id), [])

            # Refill job queue with batch IDs
            if part_batches:
                for b in part_batches:
                    job.add_pending_batch(b.batch_id)
                    b.add_job(job.id)

        # Step 4: Pop next batch ID
        with job._lock:
            if not job.pending_batches:
                return None
            batch_id = job.pending_batches.popleft()
            job.mark_batch_started(batch_id)

        # Step 5: Fetch actual Batch object
        with self._batches_lock:
            batch = self.batch_id_to_batch.get(batch_id)

        if not batch:
            self.logger.error(f"select_batch_for_job: Missing batch {batch_id} for job {job_id}")
            return None

        # Step 6: Update batch metadata (thread-safe inside Batch)
        batch.mark_accessed()

        self.logger.debug(f"Assigned batch {batch.batch_id} to job {job_id}")
        return batch

    
    def mark_batch_acknowledged_by_job(self, job_id: str, batch_id: str):
        """Called when a job finishes processing a batch."""
        with self._jobs_lock:
            job = self.jobs.get(job_id)
        if not job:
            self.logger.warning(f"Job {job_id} not found when acknowledging batch {batch_id}")
            return

        with self._batches_lock:
            batch = self.batch_id_to_batch.get(batch_id)
        if not batch:
            self.logger.warning(f"Batch {batch_id} not found when acknowledged by job {job_id}")
            return

        # Update both job and batch states
        job.mark_batch_completed(batch_id)
        batch.mark_job_done(job_id)

        # Optional: refresh scoring
        batch.update_benefit_score()

        self.logger.debug(
            f"Job {job_id} completed batch {batch_id}. "
            f"Jobs remaining: {batch.get_jobs_remaining_count()} | "
            f"Eviction eligible: {batch.eviction_eligible}"
        )



        


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("batch-manager")
    cache_host = "localhost"
    cache_port = 6379
    dataset_cfg = DatasetConfig(
        name="cifar10",
        type="image_folder",
        path="s3://sdl-cifar10/train",
        batch_size=128,
        num_partitions=2,
        shuffle=True,
        drop_last=False,
        pipeline={
            "resize": [32, 32],
            "normalize": {"mean": [0.4914, 0.4822, 0.4465], "std": [0.247, 0.2435, 0.2616]},
            "augmentations": ["RandomHorizontalFlip", "RandomCrop"],
        },
    )

    manager = BatchManager(logger, dataset_cfg, cache_host, cache_port)

    # Register a job
    job_id = manager.register_job("jobA")

    seen_in_epoch = set()
    sample_count = 0
    for step in range(391):
        batchA = manager.select_batch_for_job(job_id)
        if not batchA:
            break
        sample_count += len(batchA.samples)
        seen_in_epoch.update(batchA.samples)
        print(
            f"Step {step}: {job_id} batch {batchA.batch_id} "
            f"Batch size: {len(batchA.samples)}, Total samples: {sample_count}"
        )
