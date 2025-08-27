import logging
import random
import threading
from typing import Dict, List, Optional, Tuple, Any, Deque, Set
import numpy as np
import redis
from batchflow.core.cache_manager import CacheManager
from batchflow.core.dataset import Dataset
from batchflow.core.batch import Batch, BatchCacheStatus
from batchflow.core.job import DLTrainingJob, JobStatus
from batchflow.core.args import DatasetConfig
from batchflow.simulation.simulated_dataset import BatchFlowSimulatedDataset
from batchflow.simulation.simulated_cache import SimulatedCache

import threading
import time

class BatchScoreUpdater:
    def __init__(self, 
                 partition_epoch_batches: Dict[Tuple[int, int], List[Batch]],
                 jobs: Dict[str, DLTrainingJob],
                 cache_manager: CacheManager,
                  interval: float = 5.0, 
                  logger=None):
        
        self.partition_epoch_batches = partition_epoch_batches
        self.jobs = jobs
        self.cache_manager = cache_manager
        self.interval = interval
        self.logger = logger
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.logger.info("Starting batch score updater thread...")
        self._thread.start()

    def stop(self):
        self.logger.info("Stopping batch score updater thread...")
        self._stop_event.set()
        self._thread.join()

    def _run(self):
            while not self._stop_event.is_set():
                self.recompute_scores()
                time.sleep(self.interval)

    def recompute_scores(self):
        active_partitions = set()
        for job in self.jobs.values():
            if job.status == JobStatus.ACTIVE and job.current_epoch_partition is not None:
                active_partitions.add(job.current_epoch_partition)
        
        for epoch_partition in active_partitions:
            batches = self.partition_epoch_batches.get(epoch_partition, [])
            for batch in batches:
                batch.compute_benefit_score()
                if batch.cache_status == BatchCacheStatus.CACHED:
                    self.cache_manager.mark_batch_access(batch.batch_id, benefit_score=batch.benefit_score, is_cached=True)
                    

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
                 use_exclusive_batch_selection=True,  # Avoids assigning batches already being processed by other jobs.
                 use_substitution=True,  # Allow jobs to substitute batches across epochs within a partition
                 consider_bottleneck_sensitivity=True,  # Use data bottleneck sensitivity to prioritize batches
                 use_remote_prefetching=False,  # Allow jobs to prefetch batches from a remote cache
                 use_dynamic_partition_scheduling=True  # Dynamically assign jobs to best partition-epoch pair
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
        self.use_remote_prefetching = use_remote_prefetching
        self.use_substitution = use_substitution
        self.use_dynamic_partition_scheduling = use_dynamic_partition_scheduling
        # self.enable_exclusive_batch_selection = enable_exclusive_batch_selection
        self.consider_bottleneck_sensitivity = consider_bottleneck_sensitivity
        self.base_cache = simulated_cache if simulated_cache is not None else None
        if (self.cache_host is None or self.cache_port is None) and simulated_cache is not None:
            # self.cache = simulated_cache
            self.cache_manager = CacheManager(base_cache=simulated_cache, 
                                              policy=self.cache_policy,
                                              logger=self.logger)  # For simulated cache management
        else:
            redis_client = redis.StrictRedis(host=cache_host, port=cache_port)
            self.cache_manager = CacheManager(base_cache=redis_client, policy=self.cache_policy, logger=self.logger)  # For simulated cache management

        self.global_lock = threading.Lock()
        self.logger.info(f"BatchManager initialized with dataset {self.dataset.name} at {self.dataset.path}")
        # self.pending_evictions = set()  # batch_ids currently being evicted
        self.lookahead_limit = 200
        self.score_updater = BatchScoreUpdater(
            partition_epoch_batches=self.partition_epoch_batches,
            jobs=self.jobs,
            cache_manager=self.cache_manager,
            logger=self.logger,
            interval=5.0  # or however often you want
        )
        self.score_updater.start()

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
                    batch = Batch(batch_id, self.latest_epoch_id, partition_id, batch_indices, samples)
                    batches.append(batch)
                    self.batch_id_to_batch[batch_id] = batch
                    epoch_batch_idx += 1
                self.partition_epoch_batches[(self.latest_epoch_id, partition_id)] = batches
            self.latest_epoch_id += 1

    

    def _select_next_partition_for_job(self, job: DLTrainingJob) -> Optional[Tuple[int, int]]:
        # Step 1: Identify unassigned partitions for the current epoch
        unassigned_partitions = set(range(self.dataset.num_partitions)) - job.partitions_assigned_in_current_epoch

        # Step 2: If all partitions used, reset for next epoch
        if not unassigned_partitions:
            job.partitions_assigned_in_current_epoch = set()
            job.num_epochs_completed += 1
            unassigned_partitions = set(range(self.dataset.num_partitions))

        # Step 3: Collect candidate (epoch, partition) pairs
        candidates = []
        if  self.use_dynamic_partition_scheduling:
            # Dynamic scheduling: score all eligible partition-epoch pairs
            for (epoch_id, partition_id) in self.partition_epoch_batches:
                if partition_id in unassigned_partitions and (epoch_id, partition_id) not in job.epoch_partitions_consumed:
                    candidates.append((epoch_id, partition_id))
        else:
             # Static scheduling: pick first unassigned partition
            next_partition_id = sorted(unassigned_partitions)[0]
            for (epoch_id, partition_id) in self.partition_epoch_batches:
                if partition_id == next_partition_id and (epoch_id, partition_id) not in job.epoch_partitions_consumed:
                    candidates.append((epoch_id, partition_id))

         # Step 3.5: No candidates? Create more batches and retry
        if not candidates:
            self.logger.debug(f"Job {job.job_id}: No more partitions available. Sampling more batches.")
            self._create_batches_for_epoch()
            return self._select_next_partition_for_job(job)  # MUST return


        # Step 4: Define scoring function
        def score_partition(pair: Tuple[int, int], alpha: float = 0.5) -> float:
            epoch_id, partition_id = pair
            batches = self.partition_epoch_batches.get(pair, [])
            if not batches:
                return float('-inf')

            cached_count = sum(1 for b in batches if b.cache_status == BatchCacheStatus.CACHED)
            active_job_count = sum(
                1 for other in self.jobs.values()
                if other is not job and
                other.status == JobStatus.ACTIVE and
                other.current_epoch_partition == pair
            )
            # sensitivity = job.data_bottleneck_sensitivity_score or 1.0
            sensitivity = 1.0
            score = sensitivity * (cached_count + alpha * active_job_count)
            return score, epoch_id  # Tie-breaker: favor later epochs

        # Step 5: Select best-scoring partition
        next_partition = max(candidates, key=score_partition)
        return next_partition

    def register_job(self, job_id:Optional[str] = None) -> str:
        if not job_id:
            # Generate a new job ID if not provided
            job_id = f"job_{len(self.jobs) + 1}"
        self.jobs[job_id] = DLTrainingJob(job_id)
        return job_id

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
        # threshold = max(min(threshold, 0.95), 0.05)

        # Log the threshold and how many jobs are above/below
        above = sum(s >= threshold for s in scores)
        below = len(scores) - above
        self.logger.debug(f"Sensitivity threshold: {threshold:.3f} | Approach: {approach} | Above: {above}, Below: {below}")
        return threshold
    
    def _select_next_batch_for_job(self, job: DLTrainingJob) -> Optional[Batch]:
        """Select the next batch for a job, with cache-aware substitution and bottleneck sensitivity."""

        # --- Step 1: Ensure job has pending batches ---
        if not job.pending_batches or all(b.batch_id in job.in_progress_batches for b in job.pending_batches):
            # Mark previous partition consumed
            if job.current_epoch_partition is not None:
                self.logger.debug(
                    f"Job {job.job_id}: Finished (epoch {job.current_epoch_partition[0]}, "
                    f"partition {job.current_epoch_partition[1]})"
                )
                job.mark_partition_consumed()

            # Assign a new partition
            next_epoch_partition = self._select_next_partition_for_job(job)
            job.set_current_epoch_partition(next_epoch_partition)
            self.logger.info(
                f"Job {job.job_id}: Assigned (epoch {job.current_epoch_partition[0]}, "
                f"partition {job.current_epoch_partition[1]})"
            )
            for batch in self.partition_epoch_batches[next_epoch_partition]:
                job.pending_batches.append(batch)
                batch.add_waiting_job(job)

        # --- Step 2: Batch categorization helper ---
        cached, not_cached, in_progress = [], [], []

        def find_batch_with_status(statuses: Set[BatchCacheStatus]) -> Optional[Batch]:
            # Fast-path: reuse already seen
            if BatchCacheStatus.CACHED in statuses and cached:
                return cached[0]
            if BatchCacheStatus.NOT_CACHED in statuses and not_cached:
                return not_cached[0]
            if BatchCacheStatus.IN_PROGRESS in statuses and in_progress:
                return in_progress[0]

            # Otherwise scan with lookahead
            for i, batch in enumerate(job.pending_batches):
                if batch.batch_id in job.in_progress_batches:
                    continue
                if batch.cache_status in statuses:
                    return batch
                if batch.cache_status == BatchCacheStatus.CACHED:
                    cached.append(batch)
                elif batch.cache_status == BatchCacheStatus.NOT_CACHED:
                    not_cached.append(batch)
                elif batch.cache_status == BatchCacheStatus.IN_PROGRESS:
                    in_progress.append(batch)
                if i + 1 >= self.lookahead_limit:
                    self.logger.debug(f"Reached lookahead limit of {self.lookahead_limit} batches for job {job.job_id}.")
                    break
            return None

        # --- Step 3: Selection policy ---
        next_batch = None
        sensitivity_threshold = (
            self.get_sensitivity_threshold(top_percent=0.8, approach="percentile")
            if self.consider_bottleneck_sensitivity else 0.0
        )

        # Non-bottlenecked jobs prefer NOT_CACHED first
        if job.data_bottleneck_sensitivity_score < sensitivity_threshold:
            next_batch = find_batch_with_status({BatchCacheStatus.NOT_CACHED})

        # Otherwise or fallback: try cached (if substitution enabled)
        if next_batch is None and self.use_substitution:
            next_batch = find_batch_with_status({BatchCacheStatus.CACHED})

        # Still nothing? Try in-progress if we’ve already categorized one
        if next_batch is None:
            next_batch = find_batch_with_status({BatchCacheStatus.CACHED, BatchCacheStatus.NOT_CACHED})

        # Last resort: allow in-progress
        if next_batch is None:
            next_batch = find_batch_with_status(
                {BatchCacheStatus.CACHED, BatchCacheStatus.NOT_CACHED, BatchCacheStatus.IN_PROGRESS}
            )

        if not next_batch:
            self.logger.error(f"Job {job.job_id}: No suitable batch found in pending list despite having pending batches.")
            return None

        return next_batch




    # def _select_next_batch_for_job(self, job: DLTrainingJob) -> Optional[Batch]:
    #     next_batch = None
    #     cached, not_cached, cache_in_progress = [], [], []

    #     def find_batch_with_status(statuses: Set[BatchCacheStatus]) -> Optional[Batch]:
    #         count = 0

    #         if cached and BatchCacheStatus.CACHED in statuses:
    #             return cached[0]
    #         if cache_in_progress and BatchCacheStatus.IN_PROGRESS in statuses:
    #             return cache_in_progress[0]
    #         if not_cached and BatchCacheStatus.NOT_CACHED in statuses:
    #             return not_cached[0]

    #         for batch in job.pending_batches:
    #             if batch.batch_id in job.in_progress_batches:
    #                 continue
    #             if batch.cache_status in statuses:
    #                 return batch
                
    #             # Categorize for future lookups
    #             if batch.cache_status == BatchCacheStatus.CACHED:
    #                 cached.append(batch)
    #             elif batch.cache_status == BatchCacheStatus.NOT_CACHED:
    #                 not_cached.append(batch)
    #             elif batch.cache_status == BatchCacheStatus.IN_PROGRESS:
    #                 cache_in_progress.append(batch)
    #             count += 1
    #             if count >= self.lookahead_limit:
    #                 self.logger.debug(f"Reached lookahead limit of {self.lookahead_limit} batches for job {job.job_id}.")
    #                 break
    #         return None

    #     # Step 1: If no pending batches or all pending batches are in progress --> assign a new partition
    #     if not job.pending_batches or all(batch.batch_id in job.in_progress_batches for batch in job.pending_batches):
    #         # Mark previous partition batches as consumed
    #         if job.current_epoch_partition is not None:
    #             self.logger.debug(f"Job {job.job_id}: Finished (epoch {job.current_epoch_partition[0]}, partition {job.current_epoch_partition[1]})")
    #             job.mark_partition_consumed()

    #         # Select next suitable partition  
    #         next_epoch_partition = self._select_next_partition_for_job(job)
    #         job.set_current_epoch_partition(next_epoch_partition)
    #         self.logger.info(f"Job {job.job_id}: Assigned (epoch {job.current_epoch_partition[0]}, partition {job.current_epoch_partition[1]}).")

    #         for batch in self.partition_epoch_batches[job.current_epoch_partition]:
    #             job.pending_batches.append(batch)
    #             batch.add_waiting_job(job)  # Add job to waiting list
        
        
    #     sensitivity_threshold = (self.get_sensitivity_threshold(top_percent=0.8, approach="percentile")
    #                              if self.consider_bottleneck_sensitivity else 0.0
    #                              )
        
    #     if job.data_bottleneck_sensitivity_score < sensitivity_threshold:
    #         next_batch = find_batch_with_status({BatchCacheStatus.NOT_CACHED})  # Non-bottlenecked jobs prefer to help populate the cache

    #     if next_batch is None:
    #         if self.use_substitution:
    #             next_batch = find_batch_with_status({BatchCacheStatus.CACHED})

    #         if not next_batch and cache_in_progress:
    #             next_batch = find_batch_with_status({BatchCacheStatus.IN_PROGRESS})
        
    #     if next_batch is None:
    #         # Return the first batch not in progress
    #         next_batch = find_batch_with_status({BatchCacheStatus.CACHED, BatchCacheStatus.NOT_CACHED})

    #     if not next_batch:
    #         # Last resort: allow IN_PROGRESS
    #         next_batch = find_batch_with_status({BatchCacheStatus.CACHED, BatchCacheStatus.NOT_CACHED, BatchCacheStatus.IN_PROGRESS})

    #     if next_batch is None:
    #         self.logger.error(
    #             f"Job {job.job_id}: No suitable batch found in pending list despite having pending batches."
    #         )
    #         return None

    #     return next_batch

    # def _select_batch_for_job(self, job: DLTrainingJob) -> Optional[Batch]:
    #     next_batch = None
    
    #     def find_batch_with_status(statuses: Set[BatchCacheStatus]) -> Optional[Batch]:
    #         count = 0
    #         for batch in job.pending_batches:
    #             if batch.batch_id in job.in_progress_batches:
    #                 continue
    #             if batch.cache_status in statuses:
    #                 return batch
    #             count += 1
    #             if count >= self.lookahead_limit:
    #                 self.logger.debug(f"Reached lookahead limit of {self.lookahead_limit} batches for job {job.job_id}.")
    #                 break
    #         return None
        
    #     # Step 1: If no pending batches, assign a new partition
    #     if not job.pending_batches:
    #         # Mark previous partition batches as consumed
    #         if job.current_epoch_partition is not None:
    #             self.logger.debug(f"Job {job.job_id}: Finished (epoch {job.current_epoch_partition[0]}, partition {job.current_epoch_partition[1]})")
    #             job.mark_partition_consumed()

    #         # Select next suitable partition  
    #         next_epoch_partition = self._select_next_partition_for_job(job)
    #         job.set_current_epoch_partition(next_epoch_partition)
    #         self.logger.info(f"Job {job.job_id}: Assigned (epoch {job.current_epoch_partition[0]}, partition {job.current_epoch_partition[1]}).")

    #         for batch in self.partition_epoch_batches[job.current_epoch_partition]:
    #             job.pending_batches.append(batch)
    #             batch.add_waiting_job(job)  # Add job to waiting list


    #     # Step 2: Return a batch based on selection policy
    #     if not self.enable_exclusive_batch_selection and not self.enable_substitution:
    #         # # No special policy — just return the first that 
    #         # next_batch = job.pending_batches.popleft()
    #         # next_batch = find_batch_with_status({BatchCacheStatus.NOT_CACHED, BatchCacheStatus.CACHED})
    #         next_batch = find_batch_with_status({BatchCacheStatus.CACHED, BatchCacheStatus.NOT_CACHED, BatchCacheStatus.IN_PROGRESS})  

    #     elif self.enable_exclusive_batch_selection and not self.enable_substitution:
    #          # Return the first batch not in progress - could be NOT_CACHED or CACHED
    #         next_batch = find_batch_with_status({BatchCacheStatus.NOT_CACHED, BatchCacheStatus.CACHED})
    
    #     elif self.enable_exclusive_batch_selection and self.enable_substitution:
    #         # Bottleneck-aware selection
    #         sensitivity_threshold = (
    #             self.get_sensitivity_threshold(top_percent=0.8, approach='percentile')
    #             if self.enable_consider_bottleneck_sensitivity else 0.0
    #         )

    #         # Non-bottlenecked jobs prefer to help populate the cache
    #         if job.data_bottleneck_sensitivity_score < sensitivity_threshold:
    #             next_batch = find_batch_with_status({BatchCacheStatus.NOT_CACHED})
    #         else:
    #             next_batch = find_batch_with_status({BatchCacheStatus.CACHED})
            
    #         # Next best: any batch that’s not in progress -- maybe could add a delay here to an in-progress batch become available?
    #         if not next_batch:
    #             next_batch = find_batch_with_status({BatchCacheStatus.CACHED, BatchCacheStatus.NOT_CACHED})
    #     if not next_batch:
    #         #any batch, even those in progress - so bascilly first pending batch
    #         next_batch = find_batch_with_status({BatchCacheStatus.CACHED, BatchCacheStatus.NOT_CACHED, BatchCacheStatus.IN_PROGRESS})  
    #     if next_batch is None:
    #         self.logger.error(f"Job {job.job_id}: No suitable batch found in pending list despite having pending batches.")
    #         return None
        
    #     return next_batch

    def handle_cache_eviction_request(self, job_id: str, incoming_batch_id: str) -> Tuple[bool, Optional[str]]:
        """Handle evicting a batch so that a new batch can be cached by a job."""
        with self.global_lock:
            job = self.jobs.get(job_id)
            if job is None:
                self.logger.error(f"Job {job_id} not found.")
                return False, None
        
            incoming_batch = self.batch_id_to_batch.get(incoming_batch_id)
            if incoming_batch is None:
                self.logger.error(f"Batch {incoming_batch_id} not found.")
                return False, None # No eviction done

            incoming_score = incoming_batch.benefit_score_if_consumed_by_job(job)
            did_evict, evicted_batch_id = self.cache_manager.maybe_evict_one(incoming_score)
            if did_evict:
                #update cache status of evicted batch
                self.batch_id_to_batch.get(evicted_batch_id).mark_not_cached()
                self.logger.debug(f"Evicted batch {evicted_batch_id} to admit batch {incoming_batch_id}.")
            return did_evict, evicted_batch_id

    def assign_next_batch_to_job(self, job_id: str, is_for_sim=False) -> Tuple[Batch, bool]:
        """Assign the next batch to job and tell if it should be cached after creation.
           Returns batch_id, cache_on_miss tuple."""
        
        with self.global_lock:
            job = self.jobs[job_id]
            if job is None:
                self.logger.error(f"Job {job_id} not found.")
                return None, False

            next_batch: Batch = self._select_next_batch_for_job(job)

            if next_batch.cache_status in {BatchCacheStatus.CACHED, BatchCacheStatus.IN_PROGRESS}:
                cache_on_miss = False
            # elif next_batch.predicted_benefit_score_after_consuming(job.data_bottleneck_sensitivity_score) <= 0:
            #     cache_on_miss = False
            else:
                next_batch.mark_caching_in_progress()
                cache_on_miss = True

            job.in_progress_batches.add(next_batch.batch_id)  # Mark batch as in progress
            if is_for_sim:
                return next_batch.batch_id, cache_on_miss
            return next_batch, cache_on_miss
    

    def notify_batch_consumed(self, job_id: str, batch_id: str, batch_is_cached: bool = False):
        """Called by jobs when they finish loading a batch."""
        with self.global_lock:

            job = self.jobs.get(job_id)
            if job is None:
                self.logger.error(f"Job {job_id} not found.")
                return

            consumed_batch = self.batch_id_to_batch.get(batch_id)
            job.mark_batch_consumed(consumed_batch)
            consumed_batch.remove_waiting_job(job)  # Remove job from waiting list and recompute benefit score
            self.logger.debug(f"Job {job_id} consumed batch {batch_id}. "f"Benefit score updated to {consumed_batch.benefit_score:.3f}")
            self.cache_manager.mark_batch_access(batch_id, 
                                                benefit_score=consumed_batch.benefit_score, 
                                                is_cached=batch_is_cached)
            if batch_is_cached:
                consumed_batch.mark_cached()
            else:
                consumed_batch.mark_not_cached()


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
  