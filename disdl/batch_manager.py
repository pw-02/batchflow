from enum import Enum
import json
import logging
import random
from pathlib import Path
import threading
from typing import Dict, List, Optional, Tuple, Any, Deque, Set
from collections import deque
from datetime import datetime

import boto3
import redis

from disdl.utils import S3Url

# -------- ENUMS AND BATCH CLASS ----------

class JobStatus(str, Enum):
    ACTIVE = "ACTIVE"
    ENDED = "ENDED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"

class BatchCacheStatus(Enum):
    CACHED = "CACHED"
    IN_PROGRESS = "IN_PROGRESS" # Being built or prefetched
    NOT_CACHED = "NOT_CACHED"

class Batch:
    def __init__(self, batch_id: str, sample_indices: List[int]):
        self.batch_id = batch_id
        self.sample_indices = sample_indices
        self.cache_status: BatchCacheStatus = BatchCacheStatus.NOT_CACHED
        self.assigned_jobs: Set[str] = set()
        self.consumed_jobs: Set[str] = set()
        self.reuse_score: float = 0.0
        # self.lock = threading.Lock()  # Lock for thread-safe mutation


    def update_reuse_score(self, job_bottleneck: Dict[str, float]):
        # with self.lock:
            active_job_ids = set(job_bottleneck.keys())
            future_jobs = (self.assigned_jobs - self.consumed_jobs).intersection(active_job_ids)
            self.reuse_score = sum(job_bottleneck.get(j, 0.0) for j in future_jobs)

    def mark_cached(self):
        # with self.lock:
            self.cache_status = BatchCacheStatus.CACHED

    def mark_in_progress(self):
        # with self.lock:
            self.cache_status = BatchCacheStatus.IN_PROGRESS

    def mark_not_cached(self):
        # with self.lock:
            self.cache_status = BatchCacheStatus.NOT_CACHED

# -------- DATASET WITH PARTITIONING ----------

class Dataset:
    def __init__(self, name: str, path: str, batch_size: int, num_partitions: int, 
                 shuffle: bool, drop_last: bool, logger: Optional[logging.Logger] = None):
        self.name = name
        self.path = path.rstrip('/') + '/' if path.startswith("s3://") else path
        self.using_s3 = self.path.startswith("s3://")
        self.batch_size = batch_size
        self.num_partitions = num_partitions
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.logger = logger or logging.getLogger(__name__)
        self.samples = self._load_samples()
        self._classed_items = self._build_classed_items()
        self.partitions = self._create_partitions()
    
    def _load_samples(self) -> Dict[str, List[str]]:
        if self.using_s3:
            return self._get_samples_from_s3()
        else:
            return self._get_samples_from_disk()

    def _get_samples_from_disk(self) -> Dict[str, List[str]]:
        path = Path(self.path)
        index_file = path / "samples.json"
        if index_file.exists():
            return json.loads(index_file.read_text())

        samples = {}
        for class_dir in sorted(path.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            for img_path in class_dir.rglob("*"):
                if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    samples.setdefault(class_name, []).append(str(img_path.resolve()))

        index_file.write_text(json.dumps(samples))
        self.logger.info(f"Generated index at {index_file}")
        return samples

    def _get_samples_from_s3(self) -> Dict[str, List[str]]:
        import botocore
        s3_client = boto3.client('s3')
        s3_bucket = S3Url(self.path).bucket
        s3_prefix = S3Url(self.path).key
        index_key = f"{s3_prefix}samples.json"

        try:
            obj = s3_client.get_object(Bucket=s3_bucket, Key=index_key)
            return json.loads(obj['Body'].read().decode('utf-8'))
        except botocore.exceptions.ClientError:
            self.logger.warning(f"No existing S3 index found at {index_key}, scanning bucket.")

        samples = {}
        paginator = s3_client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=s3_bucket, Prefix=s3_prefix):
            for blob in page.get('Contents', []):
                key = blob['Key']
                if key.lower().endswith(('.jpg', '.jpeg', '.png')):
                    class_name = key[len(s3_prefix):].lstrip('/').split('/')[0]
                    samples.setdefault(class_name, []).append(key)

        s3_client.put_object(Bucket=s3_bucket, Key=index_key, Body=json.dumps(samples).encode('utf-8'))
        self.logger.info(f"Created S3 index at {index_key}")
        return samples

    def _build_classed_items(self) -> List[Tuple[str, int]]:
        items = []
        for class_idx, class_name in enumerate(sorted(self.samples)):
            for blob in self.samples[class_name]:
                items.append((blob, class_idx))
        return items

    def get_samples(self, indices: List[int]) -> List[Tuple[str, int]]:
        return [self._classed_items[i] for i in indices]

    def __len__(self) -> int:
        return len(self._classed_items)

    def _create_partitions(self) -> List[List[int]]:
        total_items = len(self._classed_items)
        indices = list(range(total_items))
        if self.shuffle:
            random.shuffle(indices)
        partitions = [[] for _ in range(self.num_partitions)]
        base_size = (total_items // self.num_partitions) // self.batch_size * self.batch_size
        current_partition = 0
        for idx in indices:
            if len(partitions[current_partition]) >= base_size:
                partitions[self.num_partitions - 1].append(idx)
            else:
                partitions[current_partition].append(idx)
            current_partition = (current_partition + 1) % self.num_partitions
        return partitions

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
    
    def update_data_bottleneck_score(self, new_score: float):
        """Update the data bottleneck score for this job."""
        # with self.lock:
        self.data_bottleneck_score = new_score
        # Optionally: recalculate reuse scores for batches if needed
        for batch in self.pending_batches:
            batch.update_reuse_score({self.job_id: self.data_bottleneck_score})
        

# -------- BATCH MANAGER ----------

class BatchManager:
    def __init__(self, logger, dataset: Dataset, redis_host, redis_port):
        self.logger: logging.Logger = logger
        self.jobs: Dict[str, DLTrainingJob] = {}
        self.dataset = dataset
        self.latest_epoch_id = 0
        self.partition_epoch_batches: Dict[Tuple[int, int], List[Batch]] = {} # (epoch, partition) -> list of Batch
        self.cached_batches: Set[str] = set()  # Set of batch_ids known to be in cache (mirrors Redis)
        self.batch_id_to_batch: Dict[str, Batch] = {}  # For fast lookup
        # self.redis_host = redis_host
        # self.redis_port = redis_port
        self.redis_client = redis.StrictRedis(host=redis_host, port=redis_port)
        self.global_lock = threading.Lock()

    def create_batches_for_epoch(self):
        with self.global_lock:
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
                    batch = Batch(batch_id, batch_indices)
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
        info: Dict = self.redis_client.info()
        used = info['used_memory']
        max_ = info.get('maxmemory', 0)
        if max_ == 0:  # No max set
            return False
        return used / max_ > threshold
    

    def get_active_jobs_bottleneck_scores(self) -> Dict[str, float]:
        return {j.job_id: j.data_bottleneck_score for j in self.jobs.values() if j.status == JobStatus.ACTIVE}

    def find_best_next_batch_for_job(self, job_id: str):
        # with self.global_lock:
        if job_id not in self.jobs:
            self.jobs[job_id] = DLTrainingJob(job_id)
            self.logger.info(f"Registered job {job_id}")
        
        job = self.jobs[job_id]
        
        if not job.pending_batches:
            # Mark previous partition batches as consumed
            if job.current_partition_epoch is not None:
                self.logger.debug(f"Job {job_id}: Marking partition epoch {job.current_partition_epoch} as consumed.")
                job.partition_epochs_consumed.add(job.current_partition_epoch)
                job.current_partition_epoch = None

            best_partition_epoch_pair = self.find_best_partition_epoch_for_job(job)
            if best_partition_epoch_pair is None:
                self.logger.debug(f"Job {job_id}: No more partitions available. Sampling more batches.")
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
            result = self.redis_client.delete(redis_key)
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

    dataset = Dataset(
        name="cifar10",
        path="s3://sdl-cifar10/train",  # change as needed
        batch_size=128,
        num_partitions=2,
        shuffle=True,
        drop_last=False,
        logger=logger
    )
    seen_in_epoch = set()
    manager = BatchManager(logger, dataset)
    sample_count =0
    for step in range(391):
        batchA:Batch = manager.select_next_batch_for_job("jobA")
        sample_count += len(batchA.sample_indices) if batchA else 0
        seen_in_epoch.update(batchA.sample_indices)
        print(f"Step {step}: jobA batch: {batchA.batch_id if batchA else 'None'}. Batch size: {len(batchA.sample_indices) if batchA else 0}. Total samples: {sample_count}")
  