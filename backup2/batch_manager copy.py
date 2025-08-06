import heapq
import logging
import random
import threading
from typing import Dict, List, Optional, Tuple, Any, Deque, Set
import redis
import json
from heapdict import heapdict
from batchflow.core import batch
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
        self.batch_id_to_batch: Dict[str, Batch] = {}  # For fast lookup
        self.cache_host = cache_host
        self.cache_port = cache_port

        if (self.cache_host is None or self.cache_port is None) and simulated_cache is not None:
            self.cache = simulated_cache
        else:
            self.cache = redis.StrictRedis(host=cache_host, port=cache_port)

        self.global_lock = threading.Lock()
        # self.shadow_cache: Set[str] = set()  # Set of batch_ids known to be in cache (mirrors Redis)
        # self.eviction_heap = heapdict()
        self.logger.info(f"BatchManager initialized with dataset {self.dataset.name} at {self.dataset.path}")
        # self.shadow_cache: Dict[str, float] = {}  # batch_id -> reuse_score
        self.pending_evictions = set()  # batch_ids currently being evicted
        self.shadow_cache = heapdict()  # batch_id -> reuse_score

    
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
        return {j.job_id: j.data_bottleneck_sensitivity_score for j in self.jobs.values() if j.status == JobStatus.ACTIVE}

    def select_batch_for_job(self, job: DLTrainingJob) -> Optional[Batch]:

        if not job.pending_batches:
            # Mark previous partition batches as consumed
            if job.current_partition_epoch is not None:
                self.logger.debug(f"Job {job.job_id}: Marking partition epoch {job.current_partition_epoch} as consumed.")
                job.partition_epochs_consumed.add(job.current_partition_epoch)
                job.current_partition_epoch = None

            best_partition_epoch_pair = self.find_best_partition_epoch_for_job(job)
            if best_partition_epoch_pair is None:
                self.logger.info(f"Job {job.job_id}: No more partitions available. Sampling more batches.")
                self.create_batches_for_epoch()
                best_partition_epoch_pair = self.find_best_partition_epoch_for_job(job)

            for batch in self.partition_epoch_batches[best_partition_epoch_pair]:
                job.pending_batches.append(batch)
                batch.assigned_jobs.add(job.job_id)
                batch.update_reuse_score(self.get_active_jobs_bottleneck_scores())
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

        self.logger.debug(f"Job {job.job_id}: No pending batches to sample.")
        return None

    # def select_eviction_candidate(self) -> Optional[str]:
    #     """
    #         Select the lowest-score cached batch for eviction, excluding pending_evictions.
    #     """
    #     for bid, score in sorted(self.shadow_cache.items(), key=lambda x: x[1]):
    #         if bid not in self.pending_evictions:
    #             self.pending_evictions.add(bid)  # Mark as pending immediately!
    #             return bid, score  # First unprotected, lowest score
    #     return None  # No unprotected batches to evict

    # def select_eviction_candidate(self) -> Optional[str]:
        
    #     # Otherwise, check eviction candidate (lowest-score batch)
    #     evict_id, min_score = self.shadow_cache.peekitem()  # (batch_id, score) from heapdict

    
    def should_cache_batch(self, batch: Batch, job_bottleneck_score: float) -> bool:
        """Decide whether to admit batch into cache (e.g., based on reuse score, cache size, etc)."""
        
        predicted_reuse_score = batch.predicted_reuse_score_after_consuming(job_bottleneck_score)  # Or however you compute this

        if batch.cache_status == BatchCacheStatus.CACHED or batch.cache_status == BatchCacheStatus.IN_PROGRESS or predicted_reuse_score <= 0:
            return False, None  # Already cached or in progress
        
         # Otherwise, check eviction candidate (lowest-score batch)
        evict_id, min_score = self.shadow_cache.peekitem()  # (batch_id, score) from heapdict
        if predicted_reuse_score > min_score:
            return True, evict_id
        else:
            return False, None
    
    def evict_batch_from_cache(self, batch_id: str) -> bool:
        if isinstance(self.cache, SimulatedCache):
            if self.check_if_batch_cached(batch_id):
                evict_ok = self.cache.remove_batch(batch_id)
                if evict_ok:
                    if batch_id in self.shadow_cache:
                        del self.shadow_cache[batch_id]
                    return True
                else:
                    return False
            else:
                # Not present in real cache, just clean up shadow cache
                if batch_id in self.shadow_cache:
                    del self.shadow_cache[batch_id]
                return False

        elif isinstance(self.cache, redis.StrictRedis):
            redis_key = batch_id
            try:
                if self.check_if_batch_cached(redis_key):
                    result = self.cache.delete(redis_key)
                    if result > 0:
                        if batch_id in self.shadow_cache:
                            del self.shadow_cache[batch_id]
                        self.logger.info(f"Evicted batch {batch_id} from Redis.")
                        return True
                    else:
                        self.logger.warning(f"Failed to evict batch {batch_id} from Redis (should not happen).")
                        return False
                else:
                    if batch_id in self.shadow_cache:
                        del self.shadow_cache[batch_id]
                    self.logger.warning(f"Batch {batch_id} not present in Redis; removed from shadow cache.")
                    return False
            except Exception as e:
                self.logger.error(f"Exception during Redis eviction for batch {batch_id}: {e}", exc_info=True)
                return False

        else:
            self.logger.error("Unknown cache type; cannot evict.")
            return False
        
    def check_if_batch_cached(self, batch_id: str) -> bool:
        """Check if a batch is cached in the simulated cache."""
        if isinstance(self.cache, SimulatedCache):
            return self.cache.batch_exists(batch_id)
        elif isinstance(self.cache, redis.StrictRedis):
            return self.cache.exists(batch_id)
        else:
            self.logger.error("Unknown cache type; cannot check if batch is cached.")
            return False


    def cache_eviction_request(self, job_id: str, batch_to_cache_id: str) -> Tuple[bool, Optional[str]]:
        """Handle evicting a batch so that a new batch can be cached by a job."""
        with self.global_lock:
            job = self.jobs.get(job_id)
            if job is None:
                self.logger.error(f"Job {job_id} not found.")
                return False, None

            batch = self.batch_id_to_batch.get(batch_to_cache_id)
            if batch is None:
                self.logger.error(f"Batch {batch_to_cache_id} not found.")
                return False, None

            # # Check if already cached
            # if self.check_if_batch_cached(batch_for_caching):
            #     if batch_for_caching not in self.shadow_cache:
            #         self.shadow_cache[batch_for_caching] = batch.reuse_score
            #     self.logger.info(f"Batch {batch_for_caching} is already cached, no eviction needed.")
            #     return False, None

            insertion_batch_predicted_reuse_score = batch.predicted_reuse_score_after_consuming(job.data_bottleneck_sensitivity_score)
            evict_id, min_score = self.shadow_cache.peekitem()  # (batch_id, score)
            if insertion_batch_predicted_reuse_score > min_score:
                evict_ok = self.evict_batch_from_cache(evict_id)
                if evict_ok:
                    self.batch_id_to_batch.get(evict_id).mark_not_cached()  # Mark evicted batch as not cached
                    self.logger.info(f"Evicted batch {evict_id} to admit batch {batch_to_cache_id}.")
                    return True, evict_id
                else:
                    self.logger.warning(f"Failed to evict batch {evict_id}.")
                    return False, None
            else:
                self.logger.info(f"No suitable eviction candidate found for batch {batch_to_cache_id}.")
                return False, None  # No eviction done
            
    
    def assign_next_batch_to_job(self, job_id: str) -> Tuple[Batch, bool]:
        """Assign the next batch to job and tell if it should be cached after creation.
           Returns a BatchAssignmentResponse (batch_id, creation_info, cache_on_miss, evict_batch_id)
        """
        with self.global_lock:
            if job_id not in self.jobs:
                self.jobs[job_id] = DLTrainingJob(job_id)

            job = self.jobs[job_id]
            # Your existing batch assignment logic here...
            next_batch = self.select_batch_for_job(job)
            if next_batch.cache_status == BatchCacheStatus.CACHED or next_batch.cache_status == BatchCacheStatus.IN_PROGRESS:
                cache_on_miss = False
            elif next_batch.predicted_reuse_score_after_consuming(job.data_bottleneck_sensitivity_score) <= 0:
                cache_on_miss = False
            else:
                cache_on_miss = True
            return next_batch, cache_on_miss
        


    def notify_batch_consumed(self, job_id: str, batch_id: str, batch_is_cached: bool = False):
        """Called by jobs when they finish loading a batch."""
        with self.global_lock:
            consumed_batch = self.batch_id_to_batch.get(batch_id)
            if not consumed_batch:
                self.logger.warning(f"Batch {batch_id} not found in batch_id_to_batch when marking consumed.")
                return
            consumed_batch.consumed_by.add(job_id)
            consumed_batch.update_reuse_score(self.get_active_jobs_bottleneck_scores())  # job_speeds can be managed in BatchManager
            self.logger.debug(f"Job {job_id} consumed batch {batch_id}. Reuse score updated to {consumed_batch.reuse_score:.3f}")

            if batch_is_cached:
                self.shadow_cache[batch_id] = consumed_batch.reuse_score  # Add or update
                consumed_batch.mark_cached()
                self.logger.debug(f"Batch {batch_id} marked as cached.")
            else:
                consumed_batch.mark_not_cached()
                self.logger.debug(f"Batch {batch_id} marked as not cached.")
    
    # def notify_batch_consumed_old(self, job_id: str, 
    #                           batch_id: str,
    #                           batch_is_cached: bool = False, 
    #                           eviction_candidate_batch_id: Optional[str] = None,
    #                           candidate_evicted: bool = False):
        
    #     """Called by jobs when they finish loading a batch."""
    #     with self.global_lock:
    #         consumed_batch = self.batch_id_to_batch.get(batch_id)
    #         if not consumed_batch:
    #             self.logger.warning(f"Batch {batch_id} not found in batch_id_to_batch when marking consumed.")
    #             return
    #         consumed_batch.consumed_by.add(job_id)
    #         consumed_batch.update_reuse_score(self.get_active_jobs_bottleneck_scores())  # job_speeds can be managed in BatchManager
    #         self.logger.debug(f"Job {job_id} consumed batch {batch_id}. Reuse score updated to {consumed_batch.reuse_score:.3f}")

    #         if batch_is_cached:
    #             self.shadow_cache[batch_id] = consumed_batch.reuse_score  # Add or update
    #             consumed_batch.mark_cached()
    #             self.logger.debug(f"Batch {batch_id} marked as cached.")
            
    #         if eviction_candidate_batch_id:
    #             self.pending_evictions.discard(eviction_candidate_batch_id)

    #         if candidate_evicted and eviction_candidate_batch_id:
    #                 if eviction_candidate_batch_id in self.shadow_cache:
    #                     del self.shadow_cache[eviction_candidate_batch_id]
    #                     self.logger.debug(f"Job {job_id} evicted batch {eviction_candidate_batch_id}.")
    #                 else:
    #                     self.logger.warning(f"Tried to evict batch {eviction_candidate_batch_id}, but it was not in shadow_cache.")
    #                 evicted_batch = self.batch_id_to_batch.get(eviction_candidate_batch_id)
    #                 if evicted_batch:
    #                     evicted_batch.mark_not_cached()
    #         # Optionally: trigger eviction if needed (reuse scores changed)
    #         # self.evict_if_needed()
      

    def update_all_reuse_scores(self):
        with self.global_lock:
            for batch in self.batch_id_to_batch.values():
                batch.update_reuse_score(self.get_active_jobs_bottleneck_scores())
    

    


    def report_training_metrics(self, job_id: str, wait_for_data_time: List[float], gpu_time: List[float]):
        """Update job performance metrics."""
        with self.global_lock:
            if job_id not in self.jobs:
                self.logger.warning(f"Job {job_id} not found when updating performance.")
                return
            job = self.jobs[job_id]
            job.update_performance(wait_times=wait_for_data_time, gpu_times=gpu_time)
            self.logger.debug(f"Updated performance for job {job_id}: data bottleneck score={job.data_bottleneck_sensitivity_score:.3f}, ")



    def print_job_data_bottleneck_scores(self):
        """Print data bottleneck sensitivity scores for all active jobs."""
        with self.global_lock:
            for job in self.jobs.values():
                if job.status == JobStatus.ACTIVE:
                    self.logger.info(f"Job {job.job_id} - Data Bottleneck Sensitivity Score: {job.data_bottleneck_sensitivity_score:.3f}")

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
  