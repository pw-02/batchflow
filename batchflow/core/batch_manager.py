import logging
import random
import threading
from typing import Dict, List, Optional, Tuple, Any, Deque, Set
import redis
import json
from batchflow.core.dataset import Dataset
from batchflow.core.batch import Batch, BatchCacheStatus
from batchflow.core.job import DLTrainingJob, JobStatus
from batchflow.core.args import DatasetConfig
from batchflow.simulation.simulated_dataset import BatchFlowSimulatedDataset
from batchflow.simulation.simulated_cache import SimulatedCache
# -------- BATCH MANAGER ----------
class BatchManager:
    def __init__(self, 
                 logger, 
                 dataset_cfg:DatasetConfig, 
                 cache_host = None, 
                 cache_port = None, 
                 simulated_cache: SimulatedCache = None,
                 simulate_dataset: BatchFlowSimulatedDataset = None):
        
        self.logger: logging.Logger = logger
        self.jobs: Dict[str, DLTrainingJob] = {}
        if dataset_cfg is None and simulate_dataset is not None:
            self.dataset = simulate_dataset
            self.logger.info("Using provided simulation dataset.")
        else:
            self.dataset = Dataset(
                name=dataset_cfg.name,
                path=dataset_cfg.path,
                batch_size=dataset_cfg.batch_size,
                num_partitions=dataset_cfg.num_partitions,
                shuffle=dataset_cfg.shuffle,
                drop_last=dataset_cfg.drop_last,
                preprocessing_pipeline=dataset_cfg.pipeline,
                logger=self.logger
            )
        self.latest_epoch_id = 0
        self.partition_epoch_batches: Dict[Tuple[int, int], List[Batch]] = {} # (epoch, partition) -> list of Batch
        self.cached_batches: Set[str] = set()  # Set of batch_ids known to be in cache (mirrors Redis)
        self.batch_id_to_batch: Dict[str, Batch] = {}  # For fast lookup
        self.cache_host = cache_host
        self.cache_port = cache_port

        if (self.cache_host is None or self.cache_port is None) and simulated_cache is not None:
            self.cache = simulated_cache
        else:
            self.cache = redis.StrictRedis(host=cache_host, port=cache_port)

        self.global_lock = threading.Lock()
        self.logger.info(f"BatchManager initialized with dataset {self.dataset.name} at {self.dataset.path}")

    
    def get_dataset_info(self) -> Dict[str, Any]:
        """Return dataset information as a dictionary."""
        return {
            'name': self.dataset.name,
            'path': self.dataset.path,
            'batch_size': self.dataset.batch_size,
            'num_partitions': self.dataset.num_partitions,
            'shuffle': self.dataset.shuffle,
            'drop_last': self.dataset.drop_last,
            'num_samples': self.dataset.num_samples,
            'num_batches': self.dataset.calc_num_batches_per_epoch(),
            'cache_host': self.cache_host,
            'cache_port': self.cache_port,
            'preprocessing_pipeline': self.dataset.preprocessing_pipeline
        }

    def create_batches_for_epoch(self):
   
            self.logger.debug(
                f"Creating batches for epoch {self.latest_epoch_id} (shuffle={self.dataset.shuffle}, drop_last={self.dataset.drop_last})"
            )
            epoch_batch_idx = 0

            for partition_id, indices in enumerate(self.dataset.partitions):
                indices = list(indices)  # Make a copy for shuffling
                if self.dataset.shuffle:
                    random.shuffle(indices)
                if self.dataset.drop_last:
                    num_batches = len(indices) // self.dataset.batch_size
                else:
                    num_batches = (len(indices) + self.dataset.batch_size - 1) // self.dataset.batch_size

                batches = []
                for part_batch_idx in range(num_batches):
                    start = part_batch_idx * self.dataset.batch_size
                    batch_indices = indices[start : start + self.dataset.batch_size]
                    if not batch_indices:
                        continue
                    # If drop_last, skip small final batch
                    if self.dataset.drop_last and len(batch_indices) < self.dataset.batch_size:
                        continue

                    batch_id = f"p{partition_id}_e{self.latest_epoch_id}_b{epoch_batch_idx}"
                    samples = self.dataset.get_samples(batch_indices)
                    batch = Batch(batch_id, batch_indices, samples)
                    batches.append(batch)
                    self.batch_id_to_batch[batch_id] = batch
                    epoch_batch_idx += 1
                self.partition_epoch_batches[(self.latest_epoch_id, partition_id)] = batches
            self.latest_epoch_id += 1


    def find_best_partition_epoch_for_job(self, job: DLTrainingJob) -> Optional[Tuple[int, int]]:
        # 1. Find partitions not assigned in this epoch
        partitions_to_consider = set(range(self.dataset.num_partitions)) - job.partitions_assigned_in_current_epoch

        if not partitions_to_consider:
            # Epoch complete for this job; reset for the next epoch
            job.partitions_assigned_in_current_epoch = set()
            job.num_epochs_completed += 1
            self.logger.info(f"Job {job.job_id} completed epoch {job.num_epochs_completed}")
            partitions_to_consider = set(range(self.dataset.num_partitions))

        # 2. Find (partition, epoch) pair with the most cached batches,
        #    where the job hasn't ever consumed that pair before, and it's not yet assigned in this epoch
        best_pair  = None
        max_cached_batches = -1
        for (epoch_id, partition_id), batches in self.partition_epoch_batches.items():
            if (epoch_id, partition_id) in job.partition_epochs_consumed:
                continue
            if partition_id not in partitions_to_consider:
                continue

            num_cached_batches = sum(batch.cache_status == BatchCacheStatus.CACHED for batch in batches)
            if num_cached_batches > max_cached_batches:
                max_cached_batches = num_cached_batches
                best_pair = (epoch_id, partition_id)
        return best_pair
    
    def cache_is_near_full(self, threshold=0.95):
        if not self.cache:
            return False
        info: Dict = self.cache.info()
        used = info['used_memory']
        max_ = info.get('maxmemory', 0)
        if max_ == 0:  # No max set
            return False
        return used / max_ > threshold
    
    def register_job(self):
        new_job_id = f"job_{len(self.jobs) + 1}"
        self.jobs[new_job_id] = DLTrainingJob(new_job_id)
        return new_job_id


    def get_active_jobs_bottleneck_scores(self) -> Dict[str, float]:
        return {j.job_id: j.data_bottleneck_score for j in self.jobs.values() if j.status == JobStatus.ACTIVE}

    def find_best_next_batch_for_job(self, job_id: str) -> Optional[Batch]:
        # with self.global_lock:
        if job_id not in self.jobs:
            self.jobs[job_id] = DLTrainingJob(job_id)
        
        job = self.jobs[job_id]
        
        if not job.pending_batches:
            # Mark previous partition batches as consumed
            if job.current_partition_epoch is not None:
                self.logger.info(f"Job {job_id}: Marking partition epoch {job.current_partition_epoch} as consumed.")
                job.partition_epochs_consumed.add(job.current_partition_epoch)
                job.current_partition_epoch = None

            best_partition_epoch_pair = self.find_best_partition_epoch_for_job(job)
            if best_partition_epoch_pair is None:
                self.logger.info(f"Job {job_id}: No more partitions available. Sampling more batches.")
                self.create_batches_for_epoch()
                best_partition_epoch_pair = self.find_best_partition_epoch_for_job(job)

            for batch in self.partition_epoch_batches[best_partition_epoch_pair]:
                job.pending_batches.append(batch) 
            job.current_partition_epoch = best_partition_epoch_pair # (epoch_id, partition_id)
            job.partitions_assigned_in_current_epoch.add(best_partition_epoch_pair[1])  # Add partition_id

        candidate = None
        for batch in job.pending_batches:
            if batch.cache_status == BatchCacheStatus.CACHED:
                job.pending_batches.remove(batch)
                return batch
            elif candidate is None and batch.cache_status != BatchCacheStatus.IN_PROGRESS:
                candidate = batch

        if candidate is not None:
            job.pending_batches.remove(candidate)
            return candidate

        if job.pending_batches:
            return job.pending_batches.popleft()

        self.logger.debug(f"Job {job_id}: No pending batches to sample.")
        return None
    
    def assign_batch_to_job(self, job_id: str) -> Tuple[Batch, bool]:
        """Assign the next batch to job and tell if it should be cached after creation.
        Returns: (batch, should_cache)
        """
        with self.global_lock:
            # Your existing batch assignment logic here...
            batch = self.find_best_next_batch_for_job(job_id)
            if batch is None:
                return None, False

            # Admission: should this batch be cached?
            should_cache = self.should_cache_batch(batch)
            # Record assignment (for reuse-score, etc)
            batch.assigned_jobs.add(job_id)
            batch.update_reuse_score(self.get_active_jobs_bottleneck_scores())  # job_speeds can be managed in BatchManager
            # Optionally: trigger eviction if needed (reuse scores changed)
            # self.evict_if_needed()
            return batch, should_cache
    
    def notify_batch_consumed(self, batch_id: str, job_id: str):
        """Called by jobs when they finish processing a batch."""
        with self.global_lock:
            batch = self.batch_id_to_batch.get(batch_id)
            if not batch:
                self.logger.warning(f"Batch {batch_id} not found in batch_id_to_batch when marking consumed.")
                return
            batch.consumed_jobs.add(job_id)
            batch.update_reuse_score(self.get_active_jobs_bottleneck_scores())  # job_speeds can be managed in BatchManager
            self.logger.info(f"Job {job_id} consumed batch {batch_id}. Reuse score updated to {batch.reuse_score:.3f}")
            # Optionally: trigger eviction if needed (reuse scores changed)
            self.evict_if_needed()
        
    def update_all_reuse_scores(self):
        with self.global_lock:
            for batch in self.batch_id_to_batch.values():
                batch.update_reuse_score(self.get_active_jobs_bottleneck_scores())
    
    
    def should_cache_batch(self, batch: Batch) -> bool:
        """Decide whether to admit batch into cache (e.g., based on reuse score, cache size, etc)."""
        if batch.cache_status == BatchCacheStatus.CACHED or batch.cache_status == BatchCacheStatus.IN_PROGRESS:
            return False  # Already cached
        # For demonstration: cache if reuse score is above median OR cache not full
        if not self.cache_is_near_full(threshold=0.95):
            return True
        # Or only admit if batch's reuse score is higher than the lowest in cache
        min_rs = min((self.batch_id_to_batch[bid].reuse_score for bid in self.cached_batches), default=0)
        return batch.reuse_score > min_rs
    
     # --- NOTIFY ON CACHE INSERTION ---
    def notify_batch_cached(self, batch_id: str):
        """Called by jobs when a batch is inserted into Redis."""
        with self.global_lock:
            self.cached_batches.add(batch_id)
            batch = self.batch_id_to_batch[batch_id]
            batch.mark_cached()
            self.logger.info(f"Batch {batch_id} is now cached.")
            # Optionally: check eviction
            self.evict_if_needed()
    
    # --- EVICTION POLICY ---
    def evict_if_needed(self):
        """Evict the lowest reuse-score batch if cache is over budget."""
        with self.global_lock:
            if self.cache_is_near_full():
                # Find batch in cache with lowest reuse score
                if not self.cached_batches:
                    self.logger.warning("No cached batches available for eviction.")
                    return
                to_evict = min(self.cached_batches, key=lambda bid: self.batch_id_to_batch[bid].reuse_score)
                # Remove from cache (local + Redis)
                self.evict_batch(to_evict)
    
    def evict_batch(self, batch_id: str):
        redis_key = f"batch:{batch_id}"
        try:
            result = self.cache.delete(redis_key)
            if result == 0:
                self.logger.warning(f"Batch {batch_id} not found in Redis for eviction (likely already gone).")
                # Proceed to update local state for eventual consistency
        except Exception as e:
            self.logger.error(f"Failed to delete batch {batch_id} from Redis: {e}")
            return  # Do not update local state!

        # At this point, either deletion was successful, or key was already gone.
        if batch_id in self.cached_batches:
            self.cached_batches.remove(batch_id)
        batch_obj = self.batch_id_to_batch.get(batch_id)
        if batch_obj:
            batch_obj.mark_not_cached()
            self.logger.info(f"Evicted batch {batch_id} from cache (reuse_score={batch_obj.reuse_score:.3f})")
        else:
            self.logger.warning(f"Tried to evict batch {batch_id} not found in batch_id_to_batch.")


# ----------- EXAMPLE USAGE ------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("batch-manager")
    cache_host = "localhost"  # Change as needed
    cache_port = 6379  # Default Redis port
    dataset_cfg = DatasetConfig(
        name="cifar10",
        type='image_folder',
        path="s3://sdl-cifar10/train",  # change as needed
        batch_size=128,
        num_partitions=2,
        shuffle=True,
        drop_last=False,
        pipeline={'resize': [32, 32], 
                  'normalize': {'mean': [0.4914, 0.4822, 0.4465], 'std': [0.247, 0.2435, 0.2616]}, 
                  'augmentations': ['RandomHorizontalFlip', 'RandomCrop']})
    seen_in_epoch = set()
    manager = BatchManager(logger,dataset_cfg, cache_host, cache_port, use_cache=False, sim_dataset=False) 
    sample_count =0
    for step in range(391):
        batchA, should_cache = manager.assign_batch_to_job("jobA")
        sample_count += len(batchA.sample_indices) if batchA else 0
        seen_in_epoch.update(batchA.sample_indices)
        print(f"Step {step}: jobA batch: {batchA.batch_id if batchA else 'None'}. Batch size: {len(batchA.sample_indices) if batchA else 0}. Total samples: {sample_count}")
  