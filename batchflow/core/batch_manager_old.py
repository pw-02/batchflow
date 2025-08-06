import logging
import random
import threading
from typing import Dict, List, Optional, Tuple, Any, Deque, Set
import numpy as np
import redis
from heapdict import heapdict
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
                 dataset_cfg: DatasetConfig, 
                 cache_host=None, 
                 cache_port=None, 
                 simulated_cache: SimulatedCache = None,
                 simulate_dataset: BatchFlowSimulatedDataset = None,
                 cache_policy='benefit_aware',  # 'benefit_aware' or 'least_recently_used'
                 enable_substitution=True,  # Allow jobs to substitute batches across epochs within a partition
                 enable_remote_prefetching=False,  # Allow jobs to prefetch batches from a remote cache
                 enable_dynamic_partition_scheduling=True  # Dynamically assign jobs to best partition-epoch pair
                ):

        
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
        self.cache_policy = cache_policy
        self.enable_substitution = enable_substitution
        self.enable_remote_prefetching = enable_remote_prefetching
        self.enable_dynamic_partition_scheduling = enable_dynamic_partition_scheduling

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
        self.partition_last_consumed = {}
        self.partition_completion_counter = 0
        self.batch_access_counter = 0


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

    def _create_batches_for_epoch(self):
   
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

                    batch_id = f"e{self.latest_epoch_id}_p{partition_id}_b{epoch_batch_idx}"
                    samples = self.dataset.get_samples(batch_indices)
                    batch = Batch(batch_id, batch_indices, samples)
                    batches.append(batch)
                    self.batch_id_to_batch[batch_id] = batch
                    epoch_batch_idx += 1
                self.partition_epoch_batches[(self.latest_epoch_id, partition_id)] = batches
            self.latest_epoch_id += 1

    # #priority: Find the best partition-epoch pair for a job based on cached batches
    # def _find_best_partition_epoch_for_job(self, job: DLTrainingJob) -> Optional[Tuple[int, int]]:
    #     # 1. Find partitions not assigned in this epoch
    #     partitions_to_consider = set(range(self.dataset.num_partitions)) - job.partitions_assigned_in_current_epoch

    #     if not partitions_to_consider:
    #         # Epoch complete for this job; reset for the next epoch
    #         job.partitions_assigned_in_current_epoch = set()
    #         job.num_epochs_completed += 1
    #         self.logger.info(f"Job {job.job_id} completed epoch {job.num_epochs_completed}")
    #         partitions_to_consider = set(range(self.dataset.num_partitions))

    #     # 2. Find (partition, epoch) pair with the most cached batches,
    #     #    where the job hasn't ever consumed that pair before, and it's not yet assigned in this epoch
    #     best_pair  = None
    #     max_cached_batches = -1
    #     for (epoch_id, partition_id), batches in self.partition_epoch_batches.items():
    #         if (epoch_id, partition_id) in job.partition_epochs_consumed:
    #             continue
    #         if partition_id not in partitions_to_consider:
    #             continue

    #         num_cached_batches = sum(batch.cache_status == BatchCacheStatus.CACHED for batch in batches)
    #         if num_cached_batches > max_cached_batches:
    #             max_cached_batches = num_cached_batches
    #             best_pair = (epoch_id, partition_id)
    #     return best_pair


    def _find_best_partition_epoch_for_job(self, job: DLTrainingJob) -> Optional[Tuple[int, int]]:
        """
        For the given job, select the (epoch_id, partition_id) pair that:
        - The job has not yet processed,
        - Is a partition the job still needs to process this epoch,
        - Is currently being worked on by the most other jobs (maximizing reuse).
        If no other jobs are on a usable partition, pick any available pair.
        """
        # 1. Find partitions not assigned in this epoch
        partitions_left = set(range(self.dataset.num_partitions)) - job.partitions_assigned_in_current_epoch
        
        # 2. If epoch done, reset for next epoch.
        if not partitions_left:
            # Epoch complete for this job; reset for the next epoch
            job.partitions_assigned_in_current_epoch = set()
            job.num_epochs_completed += 1
            # self.logger.info(f"Job {job.job_id} completed epoch. (total epochs: {job.num_epochs_completed})")
            partitions_left = set(range(self.dataset.num_partitions))
        
        # 3. Count jobs working on each (epoch, partition) pair that is a candidate for this job.
        candidate_counts = {}
        for other_job in self.jobs.values():
            if other_job is job or other_job.current_partition_epoch is None:
                continue
            epoch_id, partition_id = other_job.current_partition_epoch
            if partition_id in partitions_left and (epoch_id, partition_id) not in job.partition_epochs_consumed:
                candidate_counts[(epoch_id, partition_id)] = candidate_counts.get((epoch_id, partition_id), 0) + 1
        
        if candidate_counts:
            best_pair = max(candidate_counts, key=candidate_counts.get)
            return best_pair
        
        # 4. Fallback: For each partition needed, pick the latest epoch (highest epoch_id) that hasn't been processed
        # Gather all candidate pairs the job hasn't consumed yet, and is valid for this epoch
        job_latest_epoch_id = max((epoch_id for (epoch_id, _) in job.partition_epochs_consumed), default=-1)
        candidates = [
            (epoch_id, partition_id)
            for (epoch_id, partition_id) in self.partition_epoch_batches
            if partition_id in partitions_left and (epoch_id, partition_id) not in job.partition_epochs_consumed and epoch_id >= job_latest_epoch_id
            ]
        if not candidates:
            return None
        
        # Use the most recent completion time for each candidate (default -1 if never finished)
        def get_last_time(pair):
            return self.partition_last_consumed.get(pair, -1)
        # Choose the candidate with the most recent completion time
        best_pair = max(candidates, key=get_last_time)
        return best_pair

        # 4. If no candidates, find the pair with the most cached batches that job has not consumed.
        # best_pair = None
        # max_cached_batches = -1
        # for (epoch_id, partition_id), batches in self.partition_epoch_batches.items():
        #     if (epoch_id, partition_id) in job.partition_epochs_consumed:
        #         continue
        #     if partition_id not in partitions_left:
        #         continue

        #     num_cached_batches = sum(batch.cache_status == BatchCacheStatus.CACHED for batch in batches)
        #     if num_cached_batches > max_cached_batches:
        #         max_cached_batches = num_cached_batches
        #         best_pair = (epoch_id, partition_id)
        # return best_pair
        


        # # 5. Fallback: pick the first available unconsumed (epoch, partition) pair from the schedule.
        # job_latest_epoch_id = max((epoch_id for (epoch_id, _) in job.partition_epochs_consumed), default=-1)
        # next_epoch_id = job_latest_epoch_id + 1
        # for (epoch_id, partition_id) in self.partition_epoch_batches:
        #     if epoch_id < job_latest_epoch_id:
        #         continue
        #     if (epoch_id, partition_id) not in job.partition_epochs_consumed and partition_id in partitions_left:
        #         return (epoch_id, partition_id)

        # return None  # No available partition-epoch pairs found. The caller will handle this case.
     

    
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

    def get_sensitivity_threshold(self, top_percent=0.9, approach='percentile'):
        scores = sorted([job.data_bottleneck_sensitivity_score for job in self.jobs.values()], reverse=True)
        threshold = None

        if approach == 'percentile':
            cutoff_idx = int(len(scores) * top_percent)
            if cutoff_idx == 0:
                cutoff_idx = 1
            threshold = scores[cutoff_idx - 1]
        elif approach == 'mean':
            threshold = float(np.mean(scores))
        elif approach == 'median':
            threshold = float(np.median(scores))
        elif approach == 'absolute':
            threshold = float(top_percent)
        else:
            raise ValueError(f"Unknown threshold approach: {approach}")

        # Clamp between 0.05 and 0.95 for safety
        threshold = max(min(threshold, 0.95), 0.05)

        # Log the threshold and how many jobs are above/below
        above = sum(s >= threshold for s in scores)
        below = len(scores) - above
        self.logger.debug(f"Sensitivity threshold: {threshold:.3f} | Approach: {approach} | Above: {above}, Below: {below}")
        return threshold


    def get_active_jobs_bottleneck_scores(self) -> Dict[str, float]:
        return {j.job_id: j.data_bottleneck_sensitivity_score for j in self.jobs.values() if j.status == JobStatus.ACTIVE}

    def _mark_partition_consumed(self, job:DLTrainingJob, epoch_partition_pair):
        job.partition_epochs_consumed.add(epoch_partition_pair)
        self.partition_completion_counter += 1    # Increment the global counter
        self.partition_last_consumed[epoch_partition_pair] = self.partition_completion_counter
        job.current_partition_epoch = None



    def _select_batch_for_job(self, job: DLTrainingJob) -> Optional[Batch]:
         # If no pending batches, load new partition
        if not job.pending_batches:
            # Mark previous partition batches as consumed
            if job.current_partition_epoch is not None:
                self.logger.info(f"Job {job.job_id}: Marking (epoch {job.current_partition_epoch[0]}, partition {job.current_partition_epoch[1]}) as consumed.")
                self._mark_partition_consumed(job, job.current_partition_epoch)
    
            best_partition_epoch_pair = self._find_best_partition_epoch_for_job(job)

            if best_partition_epoch_pair is None:
                self.logger.debug(f"Job {job.job_id}: No more partitions available. Sampling more batches.")
                self._create_batches_for_epoch()
                best_partition_epoch_pair = self._find_best_partition_epoch_for_job(job)
            self.logger.info(f"Job {job.job_id}: Assigned (epoch {best_partition_epoch_pair[0]}, partition {best_partition_epoch_pair[1]}) for next batches.")
            for batch in self.partition_epoch_batches[best_partition_epoch_pair]:
                job.pending_batches.append(batch)
                batch.assigned_jobs.add(job.job_id)
                batch.update_reuse_score(self.get_active_jobs_bottleneck_scores())
            job.current_partition_epoch = best_partition_epoch_pair # (epoch_id, partition_id)
            job.partitions_assigned_in_current_epoch.add(best_partition_epoch_pair[1])  # Add partition_id

         # Get dynamic threshold
        sensitivity_threshold = self.get_sensitivity_threshold(top_percent=1.0, approach='percentile')
        #sensitivity_threshold = 0.5  # For testing, set a fixed threshold
        
        # Helper to find and remove batch with given status
        def find_and_remove(statuses):
            for batch in job.pending_batches:
                if batch.cache_status in statuses:
                    job.pending_batches.remove(batch)
                    return batch
            return None
        
         # Less bottlenecked (slow): prefer NOT_CACHED
        if job.data_bottleneck_sensitivity_score < sensitivity_threshold:
            batch = find_and_remove({BatchCacheStatus.NOT_CACHED})
            if batch:
                return batch
        else:
            # More bottlenecked (fast): prefer CACHED
            batch = find_and_remove({BatchCacheStatus.CACHED})
            if batch:
                return batch
            
        # Next best: any not IN_PROGRESS
        batch = find_and_remove({BatchCacheStatus.NOT_CACHED, BatchCacheStatus.CACHED})
        if batch:
            return batch
        # Otherwise, just pop the first one
        if job.pending_batches:
            return job.pending_batches.popleft()
        
        self.logger.warning(f"Job {job.job_id}: No pending batches to sample.")
        return None
   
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

    def handle_cache_eviction_request(self, job_id: str, batch_to_cache_id: str) -> Tuple[bool, Optional[str]]:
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
           
            # return the lowest score, If there’s a tie, it returns the earliest (lowest counter)
            evict_id, (min_score, min_counter) = self.shadow_cache.peekitem() 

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
                self.logger.debug(f"No suitable eviction candidate found for batch {batch_to_cache_id}.")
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
            next_batch = self._select_batch_for_job(job)
            if next_batch.cache_status == BatchCacheStatus.CACHED or next_batch.cache_status == BatchCacheStatus.IN_PROGRESS:
                cache_on_miss = False
            # elif next_batch.predicted_reuse_score_after_consuming(job.data_bottleneck_sensitivity_score) <= 0:
            #     cache_on_miss = False
            else:
                next_batch.mark_in_progress()
                cache_on_miss = True
            return next_batch.batch_id, cache_on_miss
        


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
                self.batch_access_counter += 1
                self.shadow_cache[batch_id] = (consumed_batch.reuse_score, self.batch_access_counter)  # Add or update
                consumed_batch.mark_cached()
                self.logger.debug(f"Batch {batch_id} marked as cached.")
            else:
                consumed_batch.mark_not_cached()
                self.logger.debug(f"Batch {batch_id} marked as not cached.")
 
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
  