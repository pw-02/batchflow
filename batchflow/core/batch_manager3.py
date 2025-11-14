import logging
import math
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
from batchflow.core.meters import RollingAverageMeter

# -------- BATCH MANAGER ----------
class BatchManager:
    def __init__(self, 
                 logger, 
                 dataset_cfg: Optional[DatasetConfig] = None,
                 cache_cfg: Optional[CacheConfig] = None,
                 simulated_cache: SimulatedCache = None,
                 simulated_dataset: BatchFlowSimulatedDataset = None,
                 max_sampling_lookahead: int = 0,
                 evict_after_use: bool = True):
        
        """Initialize BatchManager with dataset and cache configurations."""    
        self._jobs_lock = DebugLock("jobs_lock", logger)
        self._batches_lock = DebugLock("batches_lock", logger)
        self.cache_cfg: CacheConfig = cache_cfg
        self.logger: logging.Logger = logger
        self.jobs: Dict[str, DLTrainingJob] = {}
        self.batch_id_to_batch: Dict[str, Batch] = {}
        self.latest_epoch_id = -1
        self.partitioned_epoch_batches: Dict[Tuple[int, int], List[Batch]] = {}
        self.cache_manager = None
        self.max_sampling_lookahead = max_sampling_lookahead
        self.evict_after_use = evict_after_use
        
        self.batch_creation_times_on_cache_miss = RollingAverageMeter("Batch Creation Time (cache miss)", window_size=100)
        self.batch_creation_times_on_cache_hit = RollingAverageMeter("Batch Creation Time (cache hit)", window_size=100)
        self.enable_cross_job_batch_reuse = dataset_cfg.enable_cross_job_batch_reuse if dataset_cfg else True
        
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

        if self.cache_cfg.use_cache:
            redis_client = redis.StrictRedis(host=self.cache_cfg.cache_host, 
                                             port=self.cache_cfg.cache_port)
            self.cache_manager: CacheManager = CacheManager(base_cache=redis_client,
                                              policy=self.cache_cfg.cache_policy,
                                              logger=self.logger)
            self.logger.info("CacheManager initialized")
        
        if not self.cache_cfg.use_cache and simulated_cache is not None:
            self.logger.info("Using simulated cache")
            self.cache_manager: CacheManager = CacheManager(base_cache=simulated_cache,
                                              policy=self.cache_cfg.cache_policy,
                                              logger=self.logger)
    


        self.logger.info(f"BatchManager initialized with dataset {self.dataset.name}({self.dataset.path})")
         # Create initial batches for the first epoch
        # if self.enable_cross_job_batch_reuse:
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
    def register_job(self, dataset_name, gpu_time_per_batch=1) -> str:
        with self._jobs_lock:
            job_id = f"job_{len(self.jobs) + 1}_{dataset_name}"
            self.jobs[job_id] = DLTrainingJob(job_id=job_id, gpu_time_per_batch=gpu_time_per_batch, logger=self.logger)
            return job_id
    

    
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
    
    # def select_batch_for_worker(self) -> Optional[Batch]:
    #     """
    #     Selects the next batch for a worker based on *normalized* prefetch deficit,
    #     so small jobs are not starved by large jobs with deeper lookahead windows.
    #     """
    #     with self._jobs_lock:
    #         active_jobs = [j for j in self.jobs.values() if j.pending_batches]

    #     if not active_jobs:
    #         return None, None

    #     job_deficits = []
    #     for job in active_jobs:
    #         with job._lock:

    #             job.required_prefetch_depth = job.compute_required_prefetch_depth(
    #                 batch_creation_time_on_cache_miss=self.batch_creation_times_on_cache_miss.avg 
    #                 if self.batch_creation_times_on_cache_miss.count_window > 0 else 1.5
    #             )
    #             #first check window batches from the job that are currently being processed
    #             window_batches = list(job.currently_processing_batches)[:job.required_prefetch_depth]

    #             while len(window_batches) < job.required_prefetch_depth:
    #                 #look ahead into pending batches to fill the lookahead window
    #                 lookahead_index = len(window_batches)
    #                 if lookahead_index >= len(job.pending_batches):
    #                     break
    #                 next_batch_id = job.pending_batches[lookahead_index]
    #                 window_batches.append(next_batch_id)
                
    #             cache_in_progress_or_cached = 0
    #             with self._batches_lock:
    #                 for b_id in window_batches:
    #                     if (b := self.batch_id_to_batch.get(b_id)) and (
    #                         b.get_cache_status() == BatchCacheStatus.CACHED or 
    #                         b.get_cache_status() == BatchCacheStatus.IN_PROGRESS
    #                     ):
    #                         cache_in_progress_or_cached += 1

    #             deficit = job.required_prefetch_depth - cache_in_progress_or_cached
    #             normalized_deficit = max(deficit, 0) / (job.required_prefetch_depth + 1e-6)

    #             # Track absolute + normalized for optional tie-breaking
    #             job_deficits.append((job, deficit, normalized_deficit))

    #     # Step 2: Pick the job with the *highest normalized* deficit
    #     # Break ties by absolute deficit or time since last assignment
    #     job_to_fill, abs_def, norm_def = max(
    #         job_deficits,
    #         key=lambda x: (x[2], x[1], -getattr(x[0], "last_assigned_time", 0)),
    #         default=(None, 0, 0),
    #     )

    #     if not job_to_fill or norm_def <= 0:
    #         return None, None

    #     # Step 3: Select first missing batch in lookahead window
    #     with job_to_fill._lock:
    #         job_to_fill:DLTrainingJob = job_to_fill
    #         batch_id = None
    #         for b_id in job_to_fill.currently_processing_batches:
    #             if (b := self.batch_id_to_batch.get(b_id)) and b.get_cache_status() == BatchCacheStatus.NOT_CACHED:
    #                 batch_id = b_id
    #                 break
    #         if batch_id is None:
    #             for b_id in job_to_fill.pending_batches:
    #                 if (b := self.batch_id_to_batch.get(b_id)) and b.get_cache_status() == BatchCacheStatus.NOT_CACHED:
    #                     batch_id = b_id
    #                     break
            
    #         with self._batches_lock:
    #             batch = self.batch_id_to_batch.get(batch_id)
    #         if batch:
    #             #get eviction candidate from cache manager
    #             eviction_candidates = self.cache_manager.choose_eviction_candidates(incoming_score=batch.benefit_score)
    #             batch.set_caching_in_progress()
    #             return batch, eviction_candidates
    #         else:
    #             return None, eviction_candidates


    
    def select_batch_for_worker(self) -> Optional[Batch]:
        """
        Selects the next batch for a worker based on *normalized* prefetch deficit,
        so small jobs are not starved by large jobs with deeper lookahead windows.
        """
        with self._jobs_lock:
            active_jobs = [j for j in self.jobs.values() if j.pending_batches]

        if not active_jobs:
            return None, None

        job_deficits = []
        for job in active_jobs:
            with job._lock:

                job.required_prefetch_depth = job.compute_required_prefetch_depth(
                    batch_creation_time_on_cache_miss=self.batch_creation_times_on_cache_miss.avg 
                    if self.batch_creation_times_on_cache_miss.count_window > 0 else 1.5
                )
                #first check window batches from the job that are currently being processed
                window_batches = list(job.currently_processing_batches)[:job.required_prefetch_depth]

                while len(window_batches) < job.required_prefetch_depth:
                    #look ahead into pending batches to fill the lookahead window
                    lookahead_index = len(window_batches)
                    if lookahead_index >= len(job.pending_batches):
                        break
                    next_batch_id = job.pending_batches[lookahead_index]
                    window_batches.append(next_batch_id)
                
                cache_in_progress_or_cached = 0
                with self._batches_lock:
                    for b_id in window_batches:
                        if (b := self.batch_id_to_batch.get(b_id)) and (
                            b.get_cache_status() == BatchCacheStatus.CACHED or 
                            b.get_cache_status() == BatchCacheStatus.IN_PROGRESS
                        ):
                            cache_in_progress_or_cached += 1

                deficit = job.required_prefetch_depth - cache_in_progress_or_cached
                normalized_deficit = max(deficit, 0) / (job.required_prefetch_depth + 1e-6)

                # Track absolute + normalized for optional tie-breaking
                job_deficits.append((job, deficit, normalized_deficit))

        # Step 2: Pick the job with the *highest normalized* deficit
        # Break ties by absolute deficit or time since last assignment
        job_to_fill, abs_def, norm_def = max(
            job_deficits,
            key=lambda x: (x[2], x[1], -getattr(x[0], "last_assigned_time", 0)),
            default=(None, 0, 0),
        )

        if not job_to_fill or norm_def <= 0:
            return None, None

        # Step 3: Select first missing batch in lookahead window
        with job_to_fill._lock:
            job_to_fill:DLTrainingJob = job_to_fill
            batch_id = None
            for b_id in job_to_fill.currently_processing_batches:
                if (b := self.batch_id_to_batch.get(b_id)) and b.get_cache_status() == BatchCacheStatus.NOT_CACHED:
                    batch_id = b_id
                    break
            if batch_id is None:
                for b_id in job_to_fill.pending_batches:
                    if (b := self.batch_id_to_batch.get(b_id)) and b.get_cache_status() == BatchCacheStatus.NOT_CACHED:
                        batch_id = b_id
                        break
            
            with self._batches_lock:
                batch = self.batch_id_to_batch.get(batch_id)
            if batch:
                #get eviction candidate from cache manager
                eviction_candidates = self.cache_manager.choose_eviction_candidates(incoming_score=batch.benefit_score)
                batch.set_caching_in_progress()
                return batch, eviction_candidates
            else:
                return None, eviction_candidates

    def select_batch_for_job(self, job_id: str) -> Optional[Batch]:
        """Select and return the next batch object for a given job."""
        # Step 1: Lookup the job (protected by global jobs lock)
        with self._jobs_lock:
            job = self.jobs.get(job_id)
        
        if not job:
            self.logger.warning(f"select_batch_for_job: Job {job_id} not found")
            return None

        # Step 2: Refill queue if needed
        with job._lock:
            needs_refill = not job.pending_batches

        # Step 3: If empty, assign a new partition and refill queue
        if needs_refill:
            #mark current partition as consumed
            job.mark_partition_consumed()
        
            next_epoch_partition = self._select_next_partition_for_job(job)
            epoch_id, partition_id = next_epoch_partition

            # Assign partition (DLTrainingJob handles locking internally)
            job.assign_partition(epoch=epoch_id, partition=partition_id)

            # Load that partition's batches
            with self._batches_lock:
                #do a deep copy if setting enable_cross_job_batch_reuse is false
                if not self.enable_cross_job_batch_reuse:
                    part_batches = [
                        Batch(b.batch_id, b.samples.copy()) 
                        for b in self.partitioned_epoch_batches.get((epoch_id, partition_id), [])
                    ]
                else:
                    part_batches = self.partitioned_epoch_batches.get((epoch_id, partition_id), [])

            # Refill job queue with batch IDs
            if part_batches:
                for b in part_batches:
                    if not self.enable_cross_job_batch_reuse:
                        b.batch_id = f"{b.batch_id}_{job.id}"
                        self.batch_id_to_batch[b.batch_id] = b
                    job.add_pending_batch(b.batch_id)
                    b.add_job(job.id)
                    b.update_benefit_score(self.get_jobs_cache_sensitivity_scores(b.batch_id))

        batch_id = job.pending_batches.popleft()
        job.mark_batch_started(batch_id)
        batch = self.batch_id_to_batch.get(batch_id)
        return batch
    
    def batch_index(self,batch_id: str) -> int:
        # Faster than regex, zero overhead
        return int(batch_id.rsplit('b', 1)[1])



    def get_jobs_cache_sensitivity_scores(self, target_batch_id) -> dict[str, float]:
        """Return list of (job_id, sensitivity_score) tuples for all jobs."""
        job_scores={}
        for job_id, job in self.jobs.items():
            distance = 0
            # if target_batch_id in job.pending_batches:
            #     first_batch = job.pending_batches[0]
            #     first_idx  = self.batch_index(first_batch)
            #     target_idx = self.batch_index(target_batch_id)
            #     distance = target_idx - first_idx
            # else:
            #     distance = len(job.pending_batches) + 1
            
            score = job.compute_required_prefetch_depth(
                    batch_creation_time_on_cache_miss=self.batch_creation_times_on_cache_miss.avg 
                    if self.batch_creation_times_on_cache_miss.count_window > 0 else 1.5
                )
            job_scores[job_id] = score, distance
        
        return  job_scores
    

    def mark_batch_acknowledged_by_worker(self, 
                                          worker_id: str, 
                                          batch_id: str, 
                                          batch_is_cached: bool, 
                                          was_cache_hit: bool, 
                                          batch_creation_time: float,
                                          evicted_batches: List[str] = []):
        
        """Called when a worker finishes processing a batch."""
        # For now, we don't track workers in detail, so just update the batch cache status
        with self._batches_lock:
            batch = self.batch_id_to_batch.get(batch_id)

        # Update batch state
        self.cache_manager.set_batch_is_cached(batch, is_cached=batch_is_cached)

        if was_cache_hit:
            self.batch_creation_times_on_cache_hit.update(batch_creation_time)
        else:
            self.batch_creation_times_on_cache_miss.update(batch_creation_time)

        for victim_id in evicted_batches:
            with self._batches_lock:
                victim_batch = self.batch_id_to_batch.get(victim_id)

            if victim_batch is None:
                self.logger.warning(f"Worker {worker_id} reported eviction of unknown batch {victim_id}")
                continue

            self.cache_manager.set_batch_evicted(victim_batch)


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
        batch.update_benefit_score(self.get_jobs_cache_sensitivity_scores(batch.batch_id))

        if len(batch.jobs_remaining) == 0 and self.evict_after_use:
            # All jobs done with this batch
            self.cache_manager.evict_batch(batch)
        elif self.cache_manager.policy_name == 'benefit_aware':
            self.cache_manager.update_score_on_access(batch, benefit_score=batch.benefit_score)

        
        # if self.cache_manager:
        #     self.cache_manager.mark_batch_access(
        #         batch_id,
        #         benefit_score=batch.benefit_score,
        #         is_cached=(batch.get_cache_status() == BatchCacheStatus.CACHED))
    




    def update_job_performance_metrics(self, 
                                       job_id: str, 
                                       gpu_time: float,
                                       data_stall_time: float,
                                       was_cache_hit: bool):
        """Update job metrics after each batch processing."""
        with self._jobs_lock:
            job:DLTrainingJob = self.jobs.get(job_id)
        
        if not job:
            self.logger.warning(f"Job {job_id} not found when updating metrics")
            return

        job.update_performance_metrics(gpu_time, data_stall_time, was_cache_hit) 

        





        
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
