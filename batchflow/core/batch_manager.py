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
from batchflow.client.worker_client import WorkerClient
from batchflow.core.utils import DebugLock
import time
from batchflow.protos import worker_pb2

# -------- BATCH MANAGER ----------
class BatchManager:
    def __init__(self, 
                 logger, 
                 dataset_cfg: Optional[DatasetConfig] = None,
                 cache_cfg: Optional[CacheConfig] = None,
                 simulated_cache: SimulatedCache = None,
                 simulated_dataset: BatchFlowSimulatedDataset = None,
                 cache_policy='benefit_aware'):

        self.logger: logging.Logger = logger
        self.jobs: Dict[str, DLTrainingJob] = {}
        self.max_sampling_lookahead = dataset_cfg.max_sampling_lookahead
        self.consider_bottleneck_sensitivity = dataset_cfg.consider_bottleneck_sensitivity
        self.use_dynamic_partition_scheduling = dataset_cfg.use_dynamic_partition_scheduling
        self.use_prefetching = dataset_cfg.use_prefetching

        # Cache state
        self.cache_cfg: CacheConfig = cache_cfg

        # Worker state
        self.worker_clients: Dict[str, WorkerClient] = {}   # "host:port" -> WorkerClient
        self.worker_loads: Dict[str, int] = {}              # "host:port" -> outstanding tasks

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

        # Cache setup
        if self.cache_cfg.use_cache:

            if self.cache_cfg.cache_host is None or self.cache_cfg.cache_port is None:
                if simulated_cache is None:
                    raise ValueError("Cache host/port not provided and no simulated cache given.")
                self.cache_manager = CacheManager(base_cache=simulated_cache,
                                                  policy=self.cache_cfg.cache_policy,
                                                  logger=self.logger)
            else:
                redis_client = redis.StrictRedis(host=self.cache_cfg.cache_host, port=self.cache_cfg.cache_port)
                self.cache_manager = CacheManager(base_cache=redis_client,
                                                  policy=self.cache_cfg.cache_policy,
                                                  logger=self.logger)
        else:
            self.cache_manager = None
        # State
        self.latest_epoch_id = 0
        self.partition_epoch_batches: Dict[Tuple[int, int], List[Batch]] = {}
        self.batch_id_to_batch: Dict[str, Batch] = {}
        self.global_lock = DebugLock("BatchManager.global_lock", self.logger)

        self.logger.info(f"BatchManager initialized with dataset {self.dataset.name}({self.dataset.path})")

        # Prefetch manager if enabled
        self.prefetch_manager = None
        self.prefetch_manager = PrefetchManager(
                partition_epoch_batches=self.partition_epoch_batches,
                batch_id_to_batch=self.batch_id_to_batch,
                dataset=self.dataset,
                cache_manager=self.cache_manager,
                jobs=self.jobs,
                logger=self.logger
            )
        self.prefetch_manager.start(warmup_batches=0)
            
        # Create initial batches
        self._sample_batches_for_epoch()

    def update_workers(self, worker_registry: Dict[str, dict], alive_cutoff_ms: int = 120_000):
        """Refresh worker clients based on heartbeat registry."""
        now = int(time.time() * 1000)
        alive_cutoff = alive_cutoff_ms

        # Add/update alive workers
        for addr, info in worker_registry.items():
            if now - info["last_seen"] > alive_cutoff:
                continue
            if addr not in self.worker_clients:
                host, port = addr.split(":")
                client = WorkerClient(host, int(port), info["num_workers"])
                self.worker_clients[addr] = client
                self.worker_loads[addr] = 0
                self.logger.info(f"[BatchManager] Registered worker {addr} ({info['num_workers']} slots)")

        # Remove dead workers
        for addr in list(self.worker_clients.keys()):
            if addr not in worker_registry or now - worker_registry[addr]["last_seen"] > alive_cutoff:
                self.logger.warning(f"[BatchManager] Removing dead worker {addr}")
                self.worker_clients.pop(addr, None)
                self.worker_loads.pop(addr, None)
            
    # -------- Dataset / Batch creation --------
    def _sample_batches_for_epoch(self):
        """Generate batches for a new epoch and register them."""
        self.logger.info(f"Sampling batches for epoch {self.latest_epoch_id}")
        epoch_batch_idx = 0
        for partition_id, indices in enumerate(self.dataset.partitions):
            indices = list(indices)
            if self.dataset.shuffle:
                random.shuffle(indices)

            if self.dataset.drop_last:
                num_batches = len(indices) // self.dataset.batch_size
            else:
                num_batches = (len(indices) + self.dataset.batch_size - 1) // self.dataset.batch_size

            batches = []
            for part_batch_idx in range(num_batches):
                start = part_batch_idx * self.dataset.batch_size
                batch_indices = indices[start:start + self.dataset.batch_size]
                if not batch_indices:
                    continue
                if self.dataset.drop_last and len(batch_indices) < self.dataset.batch_size:
                    continue

                batch_id = f"e{self.latest_epoch_id}_p{partition_id}_b{epoch_batch_idx}"
                samples = self.dataset.get_samples(batch_indices)
                batch = Batch(batch_id, self.latest_epoch_id, partition_id, batch_indices, samples)

                self.batch_id_to_batch[batch_id] = batch
                batches.append(batch)
                epoch_batch_idx += 1

            self.partition_epoch_batches[(self.latest_epoch_id, partition_id)] = batches

        self.latest_epoch_id += 1

    # -------- Job Management --------
    def register_job(self, job_id: Optional[str] = None) -> str:
        """Register a new job with the manager."""
        with self.global_lock:
            if not job_id:
                job_id = f"job_{len(self.jobs) + 1}"
            self.jobs[job_id] = DLTrainingJob(job_id)
            return job_id

    def _select_next_partition_for_job(self, job: DLTrainingJob) -> Tuple[int, int]:
        """Pick next partition for job (dynamic or static scheduling)."""
        # Step 1: Identify unassigned partitions for the current epoch
        unassigned_partitions = set(range(self.dataset.num_partitions)) - job.partitions_assigned_in_current_epoch

         # Step 2: If all partitions used, reset for next epoch
        if not unassigned_partitions:
            job.partitions_assigned_in_current_epoch = set()
            job.num_epochs_completed += 1
            unassigned_partitions = set(range(self.dataset.num_partitions))

        # Step 3: Collect candidate (epoch, partition) pairs
        candidates = []
        if self.use_dynamic_partition_scheduling:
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
            self._sample_batches_for_epoch()
            return self._select_next_partition_for_job(job)
        
        def score_partition(pair: Tuple[int, int], alpha: float = 0.5):
            epoch_id, partition_id = pair
            batches = self.partition_epoch_batches.get(pair, [])
            cached_count = sum(1 for b in batches if b.cache_status == BatchCacheStatus.CACHED)
            active_job_count = sum(
                1 for other in self.jobs.values()
                if other is not job and other.status == JobStatus.ACTIVE and other.current_epoch_partition == pair
            )
            return (cached_count + alpha * active_job_count, epoch_id)

        return max(candidates, key=score_partition)

    def _select_next_batch_for_job(self, job: DLTrainingJob) -> Optional[Batch]:
        """Choose the next batch for a job with cache-aware prioritization."""
        if not job.pending_batches or all(b.batch_id in job.currently_processing_batches for b in job.pending_batches):
            if job.current_epoch_partition is not None:
                job.mark_partition_consumed()

            next_epoch_partition = self._select_next_partition_for_job(job)
            job.assign_partition(epoch=next_epoch_partition[0], partition=next_epoch_partition[1])

            for batch in self.partition_epoch_batches[next_epoch_partition]:
                job.add_pending_batch(batch)
        
        # --- Selection policy ---
        next_batch = None
    
        while next_batch is None and job.pending_batches:
            for candidate in job.pending_batches:
                if job.job_id in candidate.assigned_workers and candidate.batch_id not in job.currently_processing_batches:
                    job.currently_processing_batches.add(candidate.batch_id)
                    next_batch = candidate
                    break
                # if candidate.assigned_worker is not None and candidate.batch_id not in job.currently_processing_batches:
                    
                #     job.currently_processing_batches.add(candidate.batch_id)
                #     next_batch = candidate
                #     break
        # for candidate in job.pending_batches:
        #     if candidate.batch_id not in job.currently_processing_batches:
        #         job.currently_processing_batches.add(candidate.batch_id)
        #         next_batch = candidate
        #         break
        return next_batch

    # -------- Batch Operations --------
    def assign_next_batch_to_job(self, job_id: str, is_for_sim=False):
        """Assign the next batch."""
        with self.global_lock:
            job = self.jobs.get(job_id)
            next_batch = self._select_next_batch_for_job(job)
            # Pick worker with the most free slots
            # worker = max(self.worker_clients.values(), key=lambda c: c.free_slots)
            use_async = False

            # if next_batch.cache_status == BatchCacheStatus.NOT_CACHED:
            #     # should_cache = True #todo: need to add a check in here with cache manager use_async=(self.prefetch_manager.mode == "async")
            #     cache_on_miss = True
            #     try:
            #         resp = worker.prepare_batch_for_job(
            #             batch=next_batch,
            #             transform_pipeline=self.dataset.transform_pipeline_json,
            #             job_id=job.job_id,
            #             dataset_prefix=self.dataset.path,
            #             use_compression=self.dataset.use_compression,
            #             cache_on_miss=cache_on_miss,
            #             use_async=use_async
            #         )
            #         if not use_async:
            #            if resp.cache_status == worker_pb2.CACHED:
            #                 next_batch.mark_cached()
            #            else:
            #                next_batch.mark_not_cached()
            #         else:
            #             ack = resp
            #             if ack.accepted and cache_on_miss:
            #                 next_batch.mark_caching_in_progress()
            #             else:
            #                 next_batch.mark_not_cached()

            #     except Exception as e:
            #         self.logger.error(f"Failed to assign batch {next_batch.batch_id} to worker: {e}")
            #         next_batch.mark_not_cached()
            #         cache_on_miss = False
   
            # self._mark_worker_done(worker)
            assigned_worker = next_batch.assigned_workers.get(job.job_id)
            return (next_batch.batch_id,  assigned_worker, next_batch.cache_status)
    

    def mark_batch_consumed_by_job(self, job_id: str, batch_id: str):
        """Mark a batch as consumed by a job."""
        with self.global_lock:
            job = self.jobs.get(job_id)
            batch = self.batch_id_to_batch.get(batch_id)
            if job and batch:
                job.mark_batch_consumed(batch)

    def mark_consumption_failed_for_job(self, job_id: str, batch_id: str):
        """Mark a batch as unavailable for a job."""
        with self.global_lock:
            job = self.jobs.get(job_id)
            batch = self.batch_id_to_batch.get(batch_id)
            if job and batch:
                job.mark_batch_consumption_failed(batch)
            # batch.mark_not_cached() # Optionally mark batch as not cached

    def handle_cache_eviction_request(self, job_id: str, incoming_batch_id: str):
        
        with self.global_lock:
            """Request cache eviction to admit a new batch."""
            job = self.jobs.get(job_id)
            incoming_batch = self.batch_id_to_batch.get(incoming_batch_id)
            if not job or not incoming_batch:
                return False, None

            incoming_score = incoming_batch.benefit_score_if_consumed_by_job(job)
            self.cache_manager.notify_cache_full()
            did_evict, evicted_batch_id = self.cache_manager.maybe_evict_one(incoming_score)
            if did_evict:
                evicted_batch = self.batch_id_to_batch.get(evicted_batch_id)
                if evicted_batch:
                    evicted_batch.mark_not_cached()
            return did_evict, evicted_batch_id
    
    def get_sensitivity_threshold(self, top_percent=0.9, approach='percentile'):
        scores = sorted([job.data_bottleneck_sensitivity_score for job in self.jobs.values()], reverse=True)
        if not scores:
            return 0.0

        if approach == 'percentile':
            cutoff_idx = max(1, int(len(scores) * top_percent))
            return scores[cutoff_idx - 1]
        elif approach == 'mean':
            return float(np.mean(scores))
        elif approach == 'median':
            return float(np.median(scores))
        elif approach == 'absolute':
            return float(top_percent)
        else:
            raise ValueError(f"Unknown threshold approach: {approach}")

    def report_training_metrics(self, job_id: str, wait_for_data_time: List[float], gpu_time: List[float]):
        with self.global_lock:
            job = self.jobs.get(job_id)
            if not job:
                self.logger.warning(f"Job {job_id} not found when updating performance.")
                return
            job.update_performance(wait_times=wait_for_data_time, gpu_times=gpu_time)
            self.logger.debug(f"Updated performance for job {job_id}: "
                          f"data bottleneck score={job.data_bottleneck_sensitivity_score:.3f}")

    def print_job_data_bottleneck_scores(self):
        for job in self.jobs.values():
            if job.status == JobStatus.ACTIVE:
                self.logger.info(f"Job {job.job_id} - Data Bottleneck Sensitivity Score: "
                                 f"{job.data_bottleneck_sensitivity_score:.3f}")
                


    def notify_is_batched_cached(self, batch_id: str, is_cached: bool, worker_address:str, job_id: str) -> bool:
            
            batch = self.batch_id_to_batch.get(batch_id)
            batch.set_worker_assigned(job_id, worker_address)
            self.prefetch_manager.in_flight.discard((job_id, batch_id))
    
            if self.cache_cfg.use_cache:
                if not is_cached:
                    batch.mark_not_cached()
                    self.cache_manager.mark_batch_access(batch_id, benefit_score=batch.benefit_score, is_cached=False)
                else:
                    batch.mark_cached()
                self.cache_manager.mark_batch_access(batch_id, benefit_score=batch.benefit_score, is_cached=True)
    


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
        batchA, worker_id = manager.assign_next_batch_to_job(job_id)
        if not batchA:
            break
        sample_count += len(batchA.sample_indices)
        seen_in_epoch.update(batchA.sample_indices)
        print(
            f"Step {step}: {job_id} batch {batchA.batch_id} "
            f"Batch size: {len(batchA.sample_indices)}, Total samples: {sample_count}, Worker ID: {worker_id}"
        )
