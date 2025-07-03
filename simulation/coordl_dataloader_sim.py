import collections
import heapq
import logging
from typing import Dict, List, Tuple

import numpy as np
from pyparsing import deque
from sim_workloads import workloads
from sim_cache import SharedCache

# --- Logging Setup (to both file and console) ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='simulation.log',
    filemode='w'
)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logging.getLogger().addHandler(console_handler)
logger = logging.getLogger(__name__)


def get_data_fetch_time(cache_hit: bool) -> float:
    if cache_hit:
        return 0.1
    return 0.2

def get_preprocessing_time(cache_hit: bool) -> float:
    if cache_hit:
        return 0.1
    return 0.2

# --- Job Class ---
class Job:
    def __init__(self, id: str, gpu_time_per_batch: float, batches_per_job: int, num_workers: int, max_queue: int):
        self.id = id
        self.gpu_time_per_batch = gpu_time_per_batch
        self.batches_per_job = batches_per_job
        self.num_batches_processed = 0
        #self.prepared_batches = 0
        self.prepared_batches = deque()
        self.num_workers = num_workers
        self.max_queue = max_queue  # PyTorch default is 2
        self.is_training = False
        self.total_runtime = 0.0
        # For reporting:
        self.data_wait_time = 0.0
        self.last_train_blocked_time = None  # time when job started waiting for data
        self.cache_hit_count = 0
        self.cache_miss_count = 0

    def __lt__(self, other):
        return self.gpu_time_per_batch < other.gpu_time_per_batch  # Compare based on speed

    @property
    def is_complete(self) -> bool:
        return self.num_batches_processed >= self.batches_per_job
    
class CoorDLBatchScheduler:
        def __init__(self, num_batches, job_ids, shared_cache: SharedCache = None):
            self.num_batches = num_batches
            self.job_ids = list(job_ids)
            self.num_jobs = len(job_ids)
            self.all_batches = list(range(num_batches))
            self.job_owns ={}
            self.shared_cache = shared_cache

            # Map: owner_id → List[batch_id] that they own
            self.owner_to_batch_ids = self._assign_batches()

            # For each job: how many batches it has drawn from each owner
            self.job_to_owner_ptrs = {jid: [0]*self.num_jobs for jid in self.job_ids}

            # Each job rotates through the list of owners in round-robin order (starting at its own ID)
            self.job_to_next_owner_idx = {jid: self.job_ids.index(jid) for jid in self.job_ids}

            # For eviction: batch_id → set(job_ids) who have seen this batch
            self.batch_seen_by = collections.defaultdict(set)

            self.batch_processed_by = collections.defaultdict(set)
            

            
        
        def _assign_batches(self) -> Dict[str, List[str]]:
            """
            Evenly partition batches among jobs ("owners").
            Returns a dict: owner_id → list of owned batch_ids
            """
            base = self.num_batches // self.num_jobs
            extra = self.num_batches % self.num_jobs
            cursor = 0
            owner_to_batches = {}
            for i, job_id in enumerate(self.job_ids):
                count = base + (1 if i < extra else 0)
                owner_to_batches[job_id] = [b for b in self.all_batches[cursor:cursor + count]]
                cursor += count
            return owner_to_batches
        
        def get_batch_for_job(self, job_id: str):
            ptrs = self.job_to_owner_ptrs[job_id]
            owner_idx = self.job_to_next_owner_idx[job_id]

            for _ in range(self.num_jobs):  # Try all owners in round robin
                owner = self.job_ids[owner_idx]
                batch_list = self.owner_to_batch_ids[owner]
                ptr = ptrs[owner_idx]

                if ptr < len(batch_list):
                    batch_id = batch_list[ptr]
                    if job_id not in self.batch_seen_by[batch_id]:
                        is_owner = (owner == job_id)
                        self._mark_seen(job_id, batch_id)
                        return batch_id, is_owner

                # Move to next owner in round-robin
                owner_idx = (owner_idx + 1) % self.num_jobs
            return None, False  # No unseen batches available
            # raise StopIteration(f"Job {job_id} has no more unseen batches.")


        def _mark_seen(self, job_id: str, batch_id: str) -> bool:
                """
                Mark batch_id as seen by job_id. Advance the pointer for the owner, and update round-robin.
                Returns True if batch should be evicted (all jobs have seen it).
                """
                # Determine owner index for this batch
                for owner_idx, owner in enumerate(self.job_ids):
                    if batch_id in self.owner_to_batch_ids[owner]:
                        break
                else:
                    raise ValueError(f"Batch {batch_id} not found in any owner list.")

                # Advance pointer for this job's progress through this owner
                self.job_to_owner_ptrs[job_id][owner_idx] += 1

                # Mark as seen
                self.batch_seen_by[batch_id].add(job_id)

                # Rotate to next owner for this job
                self.job_to_next_owner_idx[job_id] = (self.job_to_next_owner_idx[job_id] + 1) % self.num_jobs
            
        def mark_processed(self, job_id: str, batch_id: str):
            # Mark as processed
            self.batch_processed_by[batch_id].add(job_id)
            #evict if all jobs have seen this batch
            if len(self.batch_processed_by[batch_id]) == self.num_jobs:
                if self.shared_cache:
                    logger.debug(f"BATCH EVICT: Batch {batch_id} seen by all jobs, evicting from cache at job {job_id}.")
                    self.shared_cache.remove_batch(batch_id)

        
        @staticmethod
        def self_test(num_batches=8, job_ids=('jobA', 'jobB', 'jobC', 'jobD')):
            scheduler = CoorDLBatchScheduler(num_batches=num_batches, job_ids=job_ids)
            jobs = list(job_ids)
            finished = {jid: False for jid in jobs}
            seen_batches = {jid: [] for jid in jobs}

            print("=== Assignment Trace ===")
            while not all(finished.values()):
                for jid in jobs:
                    if finished[jid]:
                        continue
                    try:
                        batch_id, is_owner = scheduler.get_batch_for_job(jid)
                        if batch_id is None:
                            finished[jid] = True
                        else:
                            print(f"{jid:4} assigned batch {batch_id} ({'owner' if is_owner else 'other'})")
                            # scheduler._mark_seen(jid, batch_id)
                            seen_batches[jid].append(batch_id)
                    except StopIteration:
                        finished[jid] = True

            print("\n=== Per-job batch access ===")
            for jid in jobs:
                print(f"{jid}: {seen_batches[jid]}")

            print("\n=== Per-batch coverage ===")
            for batch_id in range(num_batches):
                who_saw = scheduler.batch_seen_by[batch_id]
                print(f"Batch {batch_id}: seen by {who_saw}")
   


def run_coordl_simulation(
    workload: str,
    batches_per_epoch: int,
    epochs_per_job: int,
    num_partitions: int,
    num_torch_workers: int,
    hourly_compute_cost: float,
    cache_capacity: int,
    simulation_time_sec: int = None,
    syncronized_speeds: bool = True,
    queue_size: int = 1
):

    batches_per_job = batches_per_epoch * epochs_per_job
    
    event_queue: List[Tuple[float, str, Job]] = []
    jobs: List[Job] = []
    for model_name, gpu_time_per_batch in workloads[workload].items():
        new_job = Job(
            id=model_name,
            gpu_time_per_batch=gpu_time_per_batch,
            batches_per_job=batches_per_job,
            num_workers=num_torch_workers,
            max_queue=queue_size
        )
        jobs.append(new_job)
    cache = SharedCache(cache_capacity)
    scheduler = CoorDLBatchScheduler(num_batches=batches_per_job, job_ids=[job.id for job in jobs], shared_cache=cache)
    # scheduler.self_test(num_batches=batches_per_job, job_ids=[job.id for job in jobs])  # Optional: run self-test to verify batch assignment logic
    event_queue = []
    event_id = 0
    # Kick off initial batch loads per worker
    for job in jobs:
        for worker_idx in range(job.num_workers):
            heapq.heappush(event_queue, (0, "worker_load_batch", event_id, (job, None, None, worker_idx)))
            event_id += 1

    time_elapsed = 0.0

    while event_queue:
        time_elapsed, event_type, eid, payload = heapq.heappop(event_queue)
        # Early stop if time or all jobs done
        if simulation_time_sec is not None and time_elapsed > simulation_time_sec:
            logger.info(f"Simulation stopped at {time_elapsed:.2f}s due to time limit.")
            break
        if batches_per_job is not None and all(job.num_batches_processed >= batches_per_job for job in jobs):
            logger.info(f"Simulation stopped at {time_elapsed:.2f}s as all jobs reached their batch limit.")
            break

        if event_type == "worker_load_batch":
            job, batch_id, job_is_owner, worker_idx = payload
           

            if len(job.prepared_batches) < job.max_queue:
                # Only get batch if not provided
                if batch_id is None:
                    batch_id, job_is_owner = scheduler.get_batch_for_job(job.id)
                
                if batch_id is None:
                    logger.debug(f"{job.id}: Worker {worker_idx} - No more unseen batches to assign.")
                    continue

                cache_hit = cache.get_batch(batch_id)
                logger.debug(
                    f"{job.id}: Worker {worker_idx} requests batch {batch_id} at {time_elapsed:.2f}s "
                    f"({'HIT' if cache_hit else 'MISS'}; {'OWNER' if job_is_owner else 'NON-OWNER'})"
                    f" (queue={len(job.prepared_batches)}/{job.max_queue})"
                )

                if cache_hit:
                    job.cache_hit_count += 1
                    dataload_time = get_data_fetch_time(cache_hit=True) + get_preprocessing_time(cache_hit=True)
                    heapq.heappush(event_queue, (time_elapsed + dataload_time, "batch_ready", event_id, (job, batch_id, False, worker_idx)))
                    event_id += 1
                else:
                    if job_is_owner or not syncronized_speeds:
                        job.cache_miss_count += 1
                        dataload_time = get_data_fetch_time(cache_hit=False) + get_preprocessing_time(cache_hit=False)
                        heapq.heappush(event_queue, (time_elapsed + dataload_time, "batch_ready", event_id, (job, batch_id, True, worker_idx)))
                        event_id += 1
                    else:
                        logger.debug( f"{job.id}: Worker {worker_idx} waiting for owner to cache batch {batch_id} at {time_elapsed:.2f}s")
                        #job must wait for the other job to load the batch into the cache
                        heapq.heappush(event_queue, (time_elapsed + 0.01, "worker_load_batch", event_id, (job, batch_id, job_is_owner, worker_idx)))
                        event_id += 1
            else:
                # Try again soon if queue was full
                logger.debug(
                    f"{job.id}: Worker {worker_idx} queue full (len={len(job.prepared_batches)}/{job.max_queue}) at {time_elapsed:.2f}s, retrying soon"
                )
                heapq.heappush(event_queue, (time_elapsed + 0.1, "worker_load_batch", event_id, (job, batch_id, job_is_owner, worker_idx)))
                event_id += 1

        # elif event_type == "batch_ready":
        #     job, batch_id, should_cache, worker_idx = payload
        #     job.prepared_batches.append(batch_id)
        #     if should_cache:
        #         logger.debug(f"{job.id}: Worker {worker_idx} cached batch {batch_id} at {time_elapsed:.2f}s")
        #         cache.put_batch(batch_id)  # Add to cache
        #     if job.last_train_blocked_time is not None:
        #         wait = time_elapsed - job.last_train_blocked_time
        #         job.data_wait_time += wait
        #         job.last_train_blocked_time = None
        #         logger.debug(f"{job.id}: Waited {wait:.4f}s for data at {time_elapsed:.2f}s")
            
        #     # If main job is idle, schedule train
        #     if not job.is_training:
        #         heapq.heappush(event_queue, (time_elapsed, "train_batch", event_id, (job)))   
        #         event_id += 1
        #     # Worker loads next batch if total batches won't exceed
        #     if job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
        #         heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", event_id, (job, None, None, worker_idx)))
        #         event_id += 1

        elif event_type == "batch_ready":
            job, batch_id, should_cache, worker_idx = payload
            job.prepared_batches.append(batch_id)
            if should_cache:
                logger.debug(f"{job.id}: Worker {worker_idx} cached batch {batch_id} at {time_elapsed:.2f}s")
                cache.put_batch(batch_id)  # Add to cache
            if job.last_train_blocked_time is not None:
                wait = time_elapsed - job.last_train_blocked_time
                job.data_wait_time += wait
                job.last_train_blocked_time = None
                logger.debug(f"{job.id}: Waited {wait:.4f}s for data at {time_elapsed:.2f}s")
        # --- Only schedule the first train_batch event for this job here ---
            if not job.is_training and len(job.prepared_batches) == 1:
                heapq.heappush(event_queue, (time_elapsed, "train_batch", event_id, (job)))
                event_id += 1
            
            if job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
                heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", event_id, (job, None, None, worker_idx)))
                event_id += 1


        elif event_type == "train_batch":
            job:Job = payload
            if len(job.prepared_batches) > 0 and job.num_batches_processed < job.batches_per_job:
                job.is_training = True
                batch_id = job.prepared_batches.popleft()
                job.num_batches_processed += 1
                train_time = job.gpu_time_per_batch
                # job.total_runtime = time_elapsed + train_time
                heapq.heappush(event_queue, (time_elapsed + train_time, "train_batch", event_id, (job)))
                event_id += 1
                logger.debug(f"{job.id}: Finished processing batch {batch_id} at {time_elapsed + train_time:.2f}s (processed {job.num_batches_processed}/{job.batches_per_job})")
                scheduler.mark_processed(job.id, batch_id)
                job.total_runtime = time_elapsed + train_time
            else:
                # No batch ready; training is idle (waiting for data)
                # job.total_runtime = time_elapsed
                if job.id == "VVG16":
                    logger.debug(f"{job.id}: No batches ready to train at {time_elapsed:.2f}s (waiting for data)")
                if job.last_train_blocked_time is None:
                    job.last_train_blocked_time = time_elapsed
                job.is_training = False
                logger.debug(f"{job.id}: No batches ready to train at {time_elapsed:.2f}s (waiting for data)")



    print("\n=== Simulation Summary ===")
    aggregate_throughput = 0.0
    system_total_time = max((job.total_runtime for job in jobs), default=0)
    max_cache_size= cache.max_size_used if cache else 0
    for job in jobs:
        throughput = job.num_batches_processed / job.total_runtime if job.total_runtime > 0 else 0
        aggregate_throughput += throughput
        print(
            f"Job {job.id} | Batches: {job.num_batches_processed} | "
            f"Total time: {job.total_runtime:.2f}s | "
            f"Avg throughput: {throughput:.3f} batches/sec | "
            f"Cache hits: {job.cache_hit_count} | Misses: {job.cache_miss_count} | "
            f"Data wait: {job.data_wait_time:.2f}s"
        )
   
    print(
        "\n=== System Summary ==="
        f"\nSystem aggregate throughput: {aggregate_throughput:.3f} batches/sec | "
        f"Max cache size used: {max_cache_size}/{cache_capacity} | "
        f"Total simulation time: {system_total_time:.2f}s\n"
        f"----------------------------------------------\n"
    )

if __name__ == "__main__":
    workload = 'imagenet_128_nas'
    simulation_time_sec = None  # Set to a number (seconds) to limit simulation wall time
    batches_per_epoch = 200
    num_partitions = 1
    num_torch_workers = 4
    epochs_per_job = 1
    hourly_ec2_cost = 12.24
    cache_capacity = 5000 #np.inf  # Default cache capacity
    syncronized_speeds = False  # If True, all jobs run at the same speed like default CoorDL
    queue_size = num_torch_workers * 2  # Default PyTorch DataLoader queue size
    run_coordl_simulation(
        workload=workload,
        batches_per_epoch=batches_per_epoch,
        epochs_per_job=epochs_per_job,
        num_partitions=num_partitions,
        num_torch_workers=num_torch_workers,
        hourly_compute_cost=hourly_ec2_cost,
        cache_capacity=cache_capacity,
        simulation_time_sec=simulation_time_sec,
        syncronized_speeds=syncronized_speeds,
        queue_size=queue_size
    )
