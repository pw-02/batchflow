
import json
from typing import Dict, List, Tuple, Set, Optional

from omegaconf import OmegaConf
from disdl.manager.state import JobState, BatchMetadata
import random
from disdl.manager.dataset import ImageFolderDataset
import hashlib
import queue
import redis

class BatchManager:
    """
    A class to manage batch operations for a dataset.
    """
    def __init__(self, dataset:ImageFolderDataset, seed: int = 42, redis_host='localhost', redis_port=6379):
        self.dataset:ImageFolderDataset = dataset
        self.num_samples = len(dataset)
        self.pending_batches_to_build = queue.Queue()  # For worker pool
        self.jobs: Dict[str, JobState] = {}
        self.partition_batches: Dict[int, Dict[str, List[BatchMetadata]]] = {}  # partition -> epoch -> list of Batch objects
        self.batches: Dict[str, BatchMetadata] = {}            # batch_id -> Batch
        self.cache: Set[str] = set()                           # batch_ids that are cached
        self.batch_consumers: Dict[str, Set[str]] = {}  # batch_id -> set(job_ids assigned this batch)
        self.job_speeds: Dict[str, float] = {}         # job_id -> speed (batches/sec)
        self.global_epoch_idx = 0  # Global epoch index across all jobs
        #set random seed for reproducibility
        self._rng = random.Random(seed)  # Use local RNG for reproducibility
        self.sample_partition_batches()  # Initialize partition batches for the first epoch
        self.redis = redis.Redis(host=redis_host, port=redis_port)
    
    def enqueue_batch_for_creation(self, batch:BatchMetadata):
        """Enqueue all batches needing to be built by workers."""
        self.pending_batches_to_build.put(batch)
    
    def get_batch_to_build(self) -> Optional[BatchMetadata]:
        """Get a batch that needs to be built by a worker, or None if none available."""
        try:
            #get next batch from queue, no blocking
            # This will raise queue.Empty if no items are available
            next_batch:BatchMetadata = self.pending_batches_to_build.get_nowait()
            batch_id = next_batch.batch_id
            json_samples = json.dumps(self.dataset.get_samples(next_batch.indices))
            transforms_dict = OmegaConf.to_container(self.dataset.pipeline, resolve=True)
            transforms_json = json.dumps(transforms_dict)
            return batch_id, json_samples, transforms_json

        except queue.Empty:
            return None

    def sample_partition_batches(self):
        """
        For the current epoch, sample batches from each partition.
        Stores result in self.partition_batches[partition][epoch].
        """
        epoch_batch_idx = 0
        for idx, part_indices in enumerate(self.dataset.partitions):
            # Make a local copy to avoid mutating original
            indices = list(part_indices)
            if self.dataset.shuffle:
                self._rng.shuffle(indices)  # Use local RNG for deterministic shuffling
            batch_list = []
            if self.dataset.drop_last:
                num_batches = len(indices) // self.dataset.batch_size
            else:
                num_batches = (len(indices) + self.dataset.batch_size - 1) // self.dataset.batch_size
            
            for batch_idx in range(num_batches):
                start = batch_idx * self.dataset.batch_size
                batch_indices = indices[start : start + self.dataset.batch_size]
                if not batch_indices:
                    continue
                # Create a unique batch ID based on the list of indices
                id_string = ''.join(str(x) for x in batch_indices)
                unique_id = hashlib.md5(id_string.encode()).hexdigest()[:8]
                batch_id = f"p{idx}_e{self.global_epoch_idx}_b{epoch_batch_idx}_{unique_id}"
                batch = BatchMetadata(batch_id, batch_indices)
                batch_list.append(batch)
                self.batches[batch_id] = batch
                epoch_batch_idx += 1
                self.enqueue_batch_for_creation(batch)  # Enqueue for worker processing

            self.partition_batches.setdefault(idx, {})[f"p{idx}_e{self.global_epoch_idx}"] = batch_list
        self.global_epoch_idx += 1
   

    def register_job(self, job_id: str, speed: float = 1.0):
        if job_id in self.jobs:
            raise ValueError(f"Job {job_id} already registered in this dataset.")
        job = JobState(job_id, speed=speed)
        self.jobs[job_id] = job
        self.job_speeds[job_id] = speed
    
    def select_batch_for_job(self, job_id):
        job: JobState = self.jobs[job_id]
        while not job.pending_batches:
            # Mark previous batch list as consumed
            if job.current_batch_list_key is not None:
                job.consumed_batch_lists.add(job.current_batch_list_key)
                job.current_batch_list_key = None
            
            # If all partitions in epoch consumed, move to next epoch
            if not job.partitions_remaining_in_epoch:
                job.num_epoches_completed += 1
                job.partitions_remaining_in_epoch = set(self.partition_batches.keys())

            # Find best next partition/batch list (most cached batches)
            next_batch_list = None
            max_cached = -1
            for partition_key in job.partitions_remaining_in_epoch:
                for batch_list_key, batch_list in self.partition_batches[partition_key].items():
                    if batch_list_key in job.consumed_batch_lists:
                        continue
                    num_cached = sum(b.is_cached for b in batch_list)
                    if num_cached > max_cached or next_batch_list is None:
                        next_batch_list = (partition_key, batch_list_key)
                        max_cached = num_cached

            if next_batch_list is None:
                # All partitions/epoch exhausted: sample next epoch’s batch lists
                self.sample_partition_batches()
                continue

            # Assign this partition/batch list to job
            partition_key, batch_list_key = next_batch_list
            job.current_batch_list_key = batch_list_key
            job.partitions_remaining_in_epoch.remove(partition_key)
            batches = self.partition_batches[partition_key][batch_list_key]
            for batch in batches:
                batch.mark_assigned(job_id)
            job.start_partition(batches)  # Fill job.pending_batches

        # Substitution: search pending_batches for cached
        for i, batch in enumerate(job.pending_batches):
            if batch.is_cached and not batch.in_progress:
                # Assign and remove this batch
                job.pending_batches.remove(batch)
                return batch
            
        # No cached batch, pop canonical
        batch = job.pending_batches.popleft()
        return batch
    
    def prefetch_lookahead_for_job(self, job: JobState):
        lookahead_batches: List[BatchMetadata] = list(job.pending_batches)[:job.look_ahead_window]
        for batch in lookahead_batches:
            if not batch.is_cached and not batch.in_progress:
                self.enqueue_batch_for_creation(batch)
                batch.in_progress = True

    def mark_batch_consumed(self, job_id: str, batch_id: str):
        job = self.jobs[job_id]
        job.mark_batch_consumed(batch_id)
        batch = self.batches.get(batch_id)
        if batch:
            batch.mark_consumed(job_id)
            # batch.update_reuse_score(self.job_speeds)

    def mark_batch_ready(self, batch_id: str, location: str):
        batch: BatchMetadata = self.batches.get(batch_id)
        if not batch:
            raise ValueError(f"Batch {batch_id} not found.")
        batch.is_ready = True
        batch.location = location
        if location.startswith("redis://"):
            self.cache.add(batch_id)
            batch.is_cached = True


    def mark_batch_evicted(self, batch_id: str):
        self.cache.discard(batch_id)
        batch = self.batches.get(batch_id)
        if batch:
            batch.is_cached = False

    def update_all_reuse_scores(self):
        """Call after job speed or consumption changes."""
        for batch in self.batches.values():
            batch.update_reuse_score(self.job_speeds)
    
    def evict_batch_with_lowest_reuse_score(self) -> Optional[BatchMetadata]:
        self.update_all_reuse_scores()
        candidates = [batch for batch in self.batches.values() if batch.cache_status]
        if not candidates:
            return None
        victim = min(candidates, key=lambda b: b.reuse_score)
        self.mark_batch_evicted(victim.batch_id)
        return victim


if __name__ == "__main__":
    manager = BatchManager(
        dataset=ImageFolderDataset(
            path="s3://sdl-cifar10/train",
            batch_size=128,
            num_partitions=10,
            shuffle=True,
            drop_last=False,
            pipeline=None),
            seed=42)
    manager.register_job("job1", speed=1.0)
    while True:
        batch = manager.next_batch_for_job("job1")
        print(f"Next batch for job1: {batch.batch_id}")
    
    
            