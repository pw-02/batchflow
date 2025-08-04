import collections
import heapq
import logging
from typing import Dict, List, Optional, Set, Tuple
from collections import deque

import numpy as np

from sim_workloads import workloads  # your workloads dictionary
from sim_cache import SharedCache    # your cache class
from sim_reporter import SimReporter # your reporting class

# --- Logging Setup (to both file and console) ---
def setup_logging():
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

setup_logging()
logger = logging.getLogger(__name__)

def get_data_fetch_time(cache_hit: bool) -> float:
    return 0.1 if cache_hit else 0.5

def get_preprocessing_time(cache_hit: bool) -> float:
    return 0.1 if cache_hit else 0.2

class Job:
    def __init__(
        self,
        id: str,
        gpu_time_per_batch: float,
        batches_per_job: int,
        num_workers: int,
        max_queue: int
    ):
        self.id = id
        self.gpu_time_per_batch = gpu_time_per_batch
        self.batches_per_job = batches_per_job
        self.num_batches_processed = 0
        self.prepared_batches = deque()
        self.num_workers = num_workers
        self.max_queue = max_queue
        self.total_runtime = 0.0
        self.data_wait_time = 0.0
        self.cache_hit_count = 0
        self.cache_miss_count = 0
        self.last_gpu_end_time = 0.0

    def __lt__(self, other):
        return self.gpu_time_per_batch < other.gpu_time_per_batch

    @property
    def is_complete(self) -> bool:
        return self.num_batches_processed >= self.batches_per_job

class CoorDLBatchScheduler:
    def __init__(
        self,
        num_batches: int,
        job_ids: List[str],
        shared_cache: Optional[SharedCache] = None
    ):
        self.num_batches = num_batches
        self.job_ids = list(job_ids)
        self.num_jobs = len(job_ids)
        self.all_batches = list(range(num_batches))
        self.shared_cache = shared_cache

        self.owner_to_batches = self._assign_batches()
        self.job_to_owner_ptrs = {jid: [0] * self.num_jobs for jid in self.job_ids}
        self.job_to_next_owner_idx = {jid: idx for idx, jid in enumerate(self.job_ids)}
        self.batch_seen_by: Dict[int, Set[str]] = collections.defaultdict(set)
        self.batch_processed_by: Dict[int, Set[str]] = collections.defaultdict(set)

    def _assign_batches(self) -> Dict[str, List[int]]:
        base = self.num_batches // self.num_jobs
        extra = self.num_batches % self.num_jobs
        owner_to_batches = {}
        cursor = 0
        for i, job_id in enumerate(self.job_ids):
            count = base + (1 if i < extra else 0)
            owner_to_batches[job_id] = list(self.all_batches[cursor:cursor + count])
            cursor += count
        return owner_to_batches

    def get_batch_for_job(self, job_id: str) -> Tuple[Optional[int], bool]:
        ptrs = self.job_to_owner_ptrs[job_id]
        owner_idx = self.job_to_next_owner_idx[job_id]
        for _ in range(self.num_jobs):
            owner = self.job_ids[owner_idx]
            batch_list = self.owner_to_batches[owner]
            ptr = ptrs[owner_idx]
            if ptr < len(batch_list):
                batch_id = batch_list[ptr]
                if job_id not in self.batch_seen_by[batch_id]:
                    self._mark_seen(job_id, batch_id, owner_idx)
                    return batch_id, (owner == job_id)
            owner_idx = (owner_idx + 1) % self.num_jobs
        return None, False

    def _mark_seen(self, job_id: str, batch_id: int, owner_idx: int):
        self.job_to_owner_ptrs[job_id][owner_idx] += 1
        self.batch_seen_by[batch_id].add(job_id)
        self.job_to_next_owner_idx[job_id] = (owner_idx + 1) % self.num_jobs

    def mark_processed(self, job_id: str, batch_id: int):
        self.batch_processed_by[batch_id].add(job_id)
        if (
            len(self.batch_processed_by[batch_id]) == self.num_jobs
            and self.shared_cache
        ):
            logger.debug(
                f"BATCH EVICT: Batch {batch_id} seen by all jobs, evicting from cache at job {job_id}."
            )
            self.shared_cache.remove_batch(batch_id)

    @staticmethod
    def self_test(num_batches=8, job_ids=('jobA', 'jobB', 'jobC', 'jobD')):
        scheduler = CoorDLBatchScheduler(num_batches=num_batches, job_ids=list(job_ids))
        jobs = list(job_ids)
        finished = {jid: False for jid in jobs}
        seen_batches = {jid: [] for jid in jobs}
        print("=== Assignment Trace ===")
        while not all(finished.values()):
            for jid in jobs:
                if finished[jid]:
                    continue
                batch_id, is_owner = scheduler.get_batch_for_job(jid)
                if batch_id is None:
                    finished[jid] = True
                else:
                    print(f"{jid:4} assigned batch {batch_id} ({'owner' if is_owner else 'other'})")
                    seen_batches[jid].append(batch_id)
        print("\n=== Per-job batch access ===")
        for jid in jobs:
            print(f"{jid}: {seen_batches[jid]}")
        print("\n=== Per-batch coverage ===")
        for batch_id in range(num_batches):
            who_saw = scheduler.batch_seen_by[batch_id]
            print(f"Batch {batch_id}: seen by {who_saw}")

def schedule_initial_events(jobs: List[Job], event_queue: List, event_id_start: int):
    event_id = event_id_start
    for job in jobs:
        for worker_idx in range(job.num_workers):
            heapq.heappush(event_queue, (0, "worker_load_batch", event_id, (job, None, None, worker_idx)))
            event_id += 1
        # schedule training for the first batch
        heapq.heappush(event_queue, (0.25, "train_batch", event_id, (job,)))
        event_id += 1
    return event_id

def run_coordl_simulation(
    workload: str,
    batches_per_epoch: int,
    epochs_per_job: int,
    num_partitions: int,
    num_torch_workers: int,
    hourly_compute_cost: float,
    cache_capacity: int,
    simulation_time_sec: Optional[int] = None,
    syncronized_speeds: bool = True,
    queue_size: int = 1,
    reporter: Optional[SimReporter] = None
):
    batches_per_job = batches_per_epoch * epochs_per_job
    jobs: List[Job] = [
        Job(
            id=model_name,
            gpu_time_per_batch=gpu_time_per_batch,
            batches_per_job=batches_per_job,
            num_workers=num_torch_workers,
            max_queue=queue_size,
        )
        for model_name, gpu_time_per_batch in workloads[workload].items()
    ]
    cache = SharedCache(cache_capacity) if cache_capacity and cache_capacity > 0 else None
    scheduler = CoorDLBatchScheduler(
        num_batches=batches_per_job,
        job_ids=[job.id for job in jobs],
        shared_cache=cache
    )
    # scheduler.self_test(num_batches=batches_per_job, job_ids=[job.id for job in jobs])  # Optional

    event_queue = []
    event_id = schedule_initial_events(jobs, event_queue, 0)
    time_elapsed = 0.0

    while event_queue:
        time_elapsed, event_type, eid, payload = heapq.heappop(event_queue)
        # Early stop if time or all jobs done
        if simulation_time_sec is not None and time_elapsed > simulation_time_sec:
            logger.info(f"Simulation stopped at {time_elapsed:.2f}s due to time limit.")
            break
        if batches_per_job and all(job.num_batches_processed >= batches_per_job for job in jobs):
            logger.info(f"Simulation stopped at {time_elapsed:.2f}s as all jobs reached their batch limit.")
            break

        if event_type == "worker_load_batch":
            job, batch_id, job_is_owner, worker_idx = payload
            if len(job.prepared_batches) < job.max_queue:
                if batch_id is None:
                    batch_id, job_is_owner = scheduler.get_batch_for_job(job.id)
                if batch_id is None:
                    logger.debug(f"{job.id}: Worker {worker_idx} - No more unseen batches to assign.")
                    continue

                reporter.batch_started(job.id, batch_id, time_elapsed)
                cache_hit = cache.get_batch(batch_id) if cache else False

                logger.debug(
                    f"{job.id}: Worker {worker_idx} requests batch {batch_id} at {time_elapsed:.2f}s "
                    f"({'HIT' if cache_hit else 'MISS'}; {'OWNER' if job_is_owner else 'NON-OWNER'})"
                    f" (queue={len(job.prepared_batches)}/{job.max_queue})"
                )

                if cache_hit:
                    job.cache_hit_count += 1
                    dataload_time = get_data_fetch_time(True) + get_preprocessing_time(True)
                    heapq.heappush(event_queue, (time_elapsed + dataload_time, "batch_ready", event_id, (job, batch_id, False, worker_idx)))
                    event_id += 1
                    reporter.batch_loaded(job.id, batch_id, cache_hit, time_elapsed + dataload_time)
                else:
                    if job_is_owner or not syncronized_speeds:
                        job.cache_miss_count += 1
                        dataload_time = get_data_fetch_time(False) + get_preprocessing_time(False)
                        heapq.heappush(event_queue, (time_elapsed + dataload_time, "batch_ready", event_id, (job, batch_id, True, worker_idx)))
                        event_id += 1
                        reporter.batch_loaded(job.id, batch_id, cache_hit, time_elapsed + dataload_time)
                    else:
                        logger.debug(
                            f"{job.id}: Worker {worker_idx} waiting for owner to cache batch {batch_id} at {time_elapsed:.2f}s"
                        )
                        heapq.heappush(event_queue, (time_elapsed + 0.01, "worker_load_batch", event_id, (job, batch_id, job_is_owner, worker_idx)))
                        event_id += 1
            else:
                logger.debug(
                    f"{job.id}: Worker {worker_idx} queue full (len={len(job.prepared_batches)}/{job.max_queue}) at {time_elapsed:.2f}s, retrying soon"
                )
                heapq.heappush(event_queue, (time_elapsed + 0.1, "worker_load_batch", event_id, (job, batch_id, job_is_owner, worker_idx)))
                event_id += 1

        elif event_type == "batch_ready":
            job, batch_id, should_cache, worker_idx = payload
            logger.debug(f"{job.id}: Worker {worker_idx} batch {batch_id} ready at {time_elapsed:.2f}s")
            # Store (batch_id, batch_loaded_time)
            job.prepared_batches.append((batch_id, time_elapsed))

            if should_cache and cache:
                logger.debug(f"{job.id}: Worker {worker_idx} cached batch {batch_id} at {time_elapsed:.2f}s")
                cache.put_batch(batch_id)
                
            # Worker loads next batch if total batches won't exceed
            if job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
                heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", event_id, (job, None, None, worker_idx)))
                event_id += 1

        elif event_type == "train_batch":
            job, = payload
            if job.prepared_batches and job.num_batches_processed < job.batches_per_job:
                batch_id, batch_loaded_time = job.prepared_batches.popleft()
                # Calculate when GPU can start processing this batch
                # gpu_start_time = time_elapsed
                # gpu_end_time = gpu_start_time + job.gpu_time_per_batch

                gpu_start_time = max(job.last_gpu_end_time, batch_loaded_time)
                gpu_idle_time = max(0, batch_loaded_time - job.last_gpu_end_time)
                gpu_end_time = gpu_start_time + job.gpu_time_per_batch
                job.data_wait_time += gpu_idle_time if job.num_batches_processed > 0 else 0
                reporter.batch_processed(job.id, batch_id, gpu_start_time, gpu_end_time, gpu_idle_time, len(cache) if cache else 0)
                
                job.last_gpu_end_time = gpu_end_time
                job.num_batches_processed += 1
                job.total_runtime = gpu_end_time
                heapq.heappush(event_queue, (gpu_end_time, "train_batch", event_id, (job,)))
                event_id += 1
                logger.debug(
                    f"{job.id}: Finished processing batch {batch_id} at {gpu_end_time:.2f}s (processed {job.num_batches_processed}/{job.batches_per_job})"
                )
                scheduler.mark_processed(job.id, batch_id)
            else:
                heapq.heappush(event_queue, (time_elapsed + 0.01, "train_batch", event_id, (job,)))
                event_id += 1

    # Final summary
    print("\n=== Simulation Summary ===")
    aggregate_throughput = 0.0
    system_total_time = max((job.total_runtime for job in jobs), default=0)
    max_cache_size = cache.max_size_used if cache else 0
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
    reporter.finalize_job_reports()

if __name__ == "__main__":
    workload = 'imagenet_128_mobilenet'
    simulation_time_sec = None  # Set to a number (seconds) to limit simulation wall time
    batches_per_epoch = 100
    num_partitions = 1
    num_torch_workers = 1
    epochs_per_job = 1
    hourly_ec2_cost = 12.24
    cache_capacity = np.inf  # Set to e.g. np.inf for unlimited
    syncronized_speeds = False
    queue_size = num_torch_workers * 2  # Default PyTorch DataLoader queue size

    reporter = SimReporter(
        log_level='trace',
        system_name='coordl (sync)' if syncronized_speeds else 'coordl(unsync)',
        workload=workload,
        cache_capcity=cache_capacity,
        epochs_per_job=epochs_per_job,
        batches_per_epoch=batches_per_epoch,
        num_torch_workers=num_torch_workers
    )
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
        queue_size=queue_size,
        reporter=reporter
    )
