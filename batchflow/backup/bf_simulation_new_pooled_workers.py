import heapq
import logging
from collections import deque
from typing import Tuple

import time

import numpy as np
from batchflow.client.batchflow_client import BatchFlowClient
from workloads.baselines.tensorsocket import payload

BATCHFLOW_ADDRESS = "localhost:50051"
DATASET_NAME = "cifar10"

# --- Add console output ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    # datefmt="%H:%M:%S",
    handlers=[logging.FileHandler("simulation.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
)
LOGGER = logging.getLogger("simulation")

class SimulatedCache:
    def __init__(self, capacity: int, policy: str = "no-evict", num_jobs: int = 1, evict_after_use: bool = False):
        self.capacity = capacity
        self.cache = set()
        self.policy = policy  # "no-evict" (default), could extend to "lru", "benefit_aware"
        self.max_size_used = 0
        self.num_jobs = num_jobs
        self.batch_requests_counter: dict[str, int] = {}
        self.evict_after_use = evict_after_use
    
    def get(self, batch_id: str) -> bool:
        hit = batch_id in self.cache
        self.batch_requests_counter[batch_id] = self.batch_requests_counter.get(batch_id, 0) + 1
        #remove from cache if all jobs have requested it (simulating one-time use)
        if self.evict_after_use and self.batch_requests_counter[batch_id] >= self.num_jobs:
            self.cache.discard(batch_id)
        return hit
    
    def set(self, batch_id: str) -> bool:
        """
        Attempt to insert a batch into cache.
        Returns True if added, False if not (e.g., cache full under no-evict policy).
        """
        if self.evict_after_use and self.batch_requests_counter[batch_id] >= self.num_jobs:
            return False  # Do not cache if all jobs have already requested it

        if len(self.cache) < self.capacity:
            self.cache.add(batch_id)
            self.max_size_used = max(self.max_size_used, len(self.cache))
            return True
        else:
            if self.policy == "no-evict":
                self.max_size_used = max(self.max_size_used, len(self.cache))
                # LOGGER.debug(f"Cache full (policy=no-evict). Skipped insert for {batch_id}")
                return False
            else:
                # Placeholder for future eviction policies
                self.max_size_used = max(self.max_size_used, len(self.cache))   
                LOGGER.warning(f"Policy '{self.policy}' not implemented. Insert skipped for {batch_id}")
                return False
            
    def remove(self, batch_id: str):
        if batch_id in self.cache:
            self.cache.discard(batch_id)
            # LOGGER.debug(f"Cache remove: {batch_id} (size={len(self.cache)}/{self.capacity})")
    
    def is_full(self) -> bool:
        return len(self.cache) >= self.capacity
    
    def __len__(self):
        return len(self.cache)
    
    def __repr__(self):
        return f"SimulatedCache(size={len(self.cache)}, capacity={self.capacity}, policy='{self.policy}')"


class SimulatedJob:
    def __init__(self, id: str, gpu_time_per_batch: float, max_batches: int = 10, num_data_workers: int = 1):
        self.id = id
        self.gpu_time_per_batch = gpu_time_per_batch
        self.max_batches = max_batches
        self.batches_processed = 0
        self.total_cache_hits = 0
        self.total_cache_misses = 0
        self.elapsed_time = 0.0
        self.num_data_workers = num_data_workers
        self.bf_client: BatchFlowClient = None
        self.bf_ref = None  # To be set when job is created in BatchFlow
        self.end_time = 0.0
        self.batches_awaiting_processing = deque()
        self.last_gpu_end_time = 0.0
        self.data_stall_time = 0.0
        self.compute_time = 0.0
        self.max_queue_size = num_data_workers * 2  # arbitrary buffer size
        self.train_started = False

    def job_done(self) -> bool:
        return self.batches_processed >= self.max_batches
    
    def __lt__(self, other):
        return self.gpu_time_per_batch < other.gpu_time_per_batch
    
class PrefetchDataWorker:
    def __init__(self, id: int):
        self.id = id
        self.bf_client: BatchFlowClient = BatchFlowClient(BATCHFLOW_ADDRESS)
    
# ---------------------------------------------------------------------
# Main simulation logic
# ---------------------------------------------------------------------
    
def run_nas_simulation(
        jobs: list[SimulatedJob], 
        data_workers: list[PrefetchDataWorker],
        cache: SimulatedCache, 
        batch_load_time_with_cache: float, 
        batch_load_time_without_cache: float
    ):

    event_queue = []
    event_id = 0
    time_elapsed = 0.0

    # -----------------------------------------------------------------
    # Job initialization
    # -----------------------------------------------------------------
    #setup jobs and initial events
    for data_worker in data_workers:
        heapq.heappush(event_queue, (0, "start_prefetch_batch", event_id, (data_worker,)))
        event_id += 1

    for job in jobs:
        job.bf_client = BatchFlowClient(BATCHFLOW_ADDRESS)
        job.bf_ref = job.bf_client.create_job(dataset_name=DATASET_NAME)
        for worker_idx in range(job.num_data_workers):
            heapq.heappush(event_queue, (0, "job_load_batch", event_id, (job, worker_idx)))
            event_id += 1

    # -----------------------------------------------------------------
    # Main simulation loop
    # -----------------------------------------------------------------
    
    while event_queue:
        # stop if all jobs are complete
        if all(job.job_done() for job in jobs):
            LOGGER.info(f"All jobs completed after {time_elapsed:.4f} seconds.")
            break

        time_elapsed, event_type, _, event_data = heapq.heappop(event_queue)

        # -------------------------------------------------------------
        # Load batch from dataset / cache
        # -------------------------------------------------------------
        if event_type == "start_prefetch_batch":
            event_data: Tuple[PrefetchDataWorker] = event_data 
            data_worker, = event_data
            if data_worker.id == 2:
                pass
            
            response = data_worker.bf_client.worker_next_batch(worker_id="prefetch_worker")
            if response.message == "No more batches available":
                #reschedule check
                if data_worker.id == 2:
                    pass
                heapq.heappush(event_queue, (time_elapsed + 0.1,"start_prefetch_batch",event_id, (data_worker,)))
                event_id += 1
                continue

            batch_id = response.batch.batch_id
            LOGGER.debug(f"{time_elapsed:.2f} | Data Worker {data_worker.id} started prefetching batch {batch_id}")
            
            in_cache = cache.get(batch_id)
            load_time = batch_load_time_with_cache if in_cache else batch_load_time_without_cache
            # Schedule when batch finishes loading
            heapq.heappush(event_queue, (time_elapsed + load_time,"end_prefetch_batch",event_id, (data_worker, batch_id)),)
            event_id += 1
        
        elif event_type == "end_prefetch_batch":
            event_data: Tuple[PrefetchDataWorker, str] = event_data 
            data_worker, batch_id = event_data

            # Try inserting into cache if not present
            inserted = cache.set(batch_id)
            LOGGER.debug(f"{time_elapsed:.2f} | Data Worker {data_worker.id} finished prefetching batch {batch_id}")
            # Report batch ready
            data_worker.bf_client.worker_acknowledge_batch(
                worker_id=str(data_worker.id),
                batch_id=batch_id,
                batch_is_cached=inserted
            )
            # Schedule next prefetch
            heapq.heappush(event_queue, (time_elapsed, "start_prefetch_batch", event_id, (data_worker,)))
            event_id += 1
        
        elif event_type == "job_load_batch":
            event_data: Tuple[SimulatedJob, int] = event_data 
            job, worker_idx = event_data

            if len(job.batches_awaiting_processing) >= job.max_queue_size:
                heapq.heappush(event_queue, (time_elapsed + 0.1,"job_load_batch",event_id, (job, worker_idx)))
                continue

            response = job.bf_client.job_next_batch(job_id=job.bf_ref)
            batch_id = response.batch.batch_id
            LOGGER.debug(f"{time_elapsed:.2f} | Job {job.id} assigned batch {batch_id}")
            is_cache_hit = cache.get(batch_id)
            if is_cache_hit:
                # Schedule when batch finishes loading
                heapq.heappush(event_queue, (time_elapsed,"batch_ready",event_id, (job, worker_idx, batch_id, is_cache_hit)),)
                event_id += 1
            else:
                # Schedule when batch finishes loading
                heapq.heappush(event_queue, (time_elapsed + 0.01,"pool_cache_until_batch_available",event_id, (job, worker_idx, batch_id)),)
                event_id += 1
            

        
        elif event_type == "pool_cache_until_batch_available":
            event_data: Tuple[SimulatedJob, int, str] = event_data
            job, worker_idx, batch_id = event_data
            in_cache = cache.get(batch_id)
            if not in_cache:
                # Reschedule check
                heapq.heappush(event_queue, (time_elapsed + 0.1,"pool_cache_until_batch_available",event_id, (job, worker_idx, batch_id)),)
                event_id += 1
                continue
            else:
                load_time = batch_load_time_with_cache
                 # Schedule when batch finishes loading
                heapq.heappush(event_queue, (time_elapsed,"batch_ready",event_id, (job, worker_idx, batch_id, False)),)
                event_id += 1

        
        elif event_type == "batch_ready":
            event_data: Tuple[SimulatedJob, int, str, bool] = event_data
            job, worker_idx, batch_id, was_cache_hit = event_data

             # Try inserting into cache if not present
            job.batches_awaiting_processing.append((batch_id, time_elapsed, was_cache_hit))

            # Schedule next batch load if more remain
            if len(job.batches_awaiting_processing) + job.batches_processed < job.max_batches:
                heapq.heappush(event_queue, (time_elapsed, "job_load_batch", event_id, (job, worker_idx)))
                event_id += 1

            # Start GPU loop if not already started
            if not job.train_started:
                job.train_started = True
                heapq.heappush(event_queue, (time_elapsed, "train_batch", event_id, (job,)))
                event_id += 1
            
            job.bf_client.job_acknowledge_batch(
                job_id=job.bf_ref,
                batch_id=batch_id,
                batch_is_cached=was_cache_hit
            )

            LOGGER.debug(f"{time_elapsed:.2f} | Job {job.id} finished loading batch {batch_id}")
               
        # -------------------------------------------------------------
        # GPU begins processing
        # -------------------------------------------------------------
        elif event_type == "train_batch":
            event_data: Tuple[SimulatedJob] = event_data
            job, = event_data

            if job.job_done():
                # job.bf_client.end_job(job_id=job.bf_ref)
                job.end_time = time_elapsed
                LOGGER.info(
                    f"{time_elapsed:.2f}s | {job.id} completed {job.batches_processed} batches | "
                    f"hits={job.total_cache_hits}, misses={job.total_cache_misses}, "
                    f"stall={job.data_stall_time:.3f}s, GPU={job.compute_time:.3f}s"
                )
                continue
            
            if job.batches_awaiting_processing:
                batch_id, batch_ready_time, was_cache_hit = job.batches_awaiting_processing.popleft()
                 # Update stats
                if was_cache_hit:
                    job.total_cache_hits += 1
                else:
                    job.total_cache_misses += 1

                gpu_start = max(time_elapsed, job.last_gpu_end_time, batch_ready_time)
                gpu_idle = max(0, batch_ready_time - job.last_gpu_end_time)
                job.data_stall_time += gpu_idle

                if gpu_idle > 0:
                    LOGGER.info(
                        f"{time_elapsed:.2f}s | {job.id} GPU idle for {gpu_idle:.2f}s before processing batch {batch_id}"
                    )

                gpu_end = gpu_start + job.gpu_time_per_batch
                job.last_gpu_end_time = gpu_end
                job.compute_time += job.gpu_time_per_batch

                heapq.heappush(event_queue, (gpu_end, "end_train_batch", event_id, (job, batch_id, gpu_idle)))
                event_id += 1
            else:
                # wait for next ready batch
                heapq.heappush(event_queue, (time_elapsed + 0.1, "train_batch", event_id, (job,)))
                event_id += 1
        
        # -------------------------------------------------------------
        # GPU finishes batch
        # -------------------------------------------------------------
        elif event_type == "end_train_batch":
            event_data: Tuple[SimulatedJob, str, float] = event_data
            job, batch_id, gpu_idle = event_data

            job.batches_processed += 1
            job.elapsed_time = time_elapsed
            LOGGER.debug(
                f"{time_elapsed:.2f}s | {job.id} finished batch {batch_id} "
                f"({job.batches_processed}/{job.max_batches})"
            )

              # Schedule next training iteration
            heapq.heappush(event_queue, (time_elapsed, "train_batch", event_id, (job,)))
            job.bf_client.report_metrics(
                job_id=job.bf_ref,
                gpu_time=job.gpu_time_per_batch,
                data_stall_time=batch_load_time_without_cache,
                was_cache_hit=False
            )
            event_id += 1


    #PRINT SUMMARY
    LOGGER.info("=== Job Summary ===")
    aggreagted_throughput = 0.0
    aggregrated_peak_throughput = 0.0
    aggregrated_data_stall = 0.0
    aggreagted_cache_hits = 0
    aggreagted_cache_misses = 0
    aggreagted_batches_processed = 0
    aggreagted_compute_time = 0.0

    for job in jobs:
        throughput = job.batches_processed / job.elapsed_time
        peak_time = job.gpu_time_per_batch * job.batches_processed
        peak_throughput = job.batches_processed / peak_time if peak_time > 0 else 0.0
        aggreagted_throughput += throughput
        aggregrated_peak_throughput += peak_throughput
        aggregrated_data_stall += job.data_stall_time 
        aggreagted_cache_hits += job.total_cache_hits
        aggreagted_cache_misses += job.total_cache_misses
        aggreagted_batches_processed += job.batches_processed
        aggreagted_compute_time += job.compute_time

        LOGGER.info(
            f"{job.id} | Throughput: {throughput:.2f}/{peak_throughput:.2f} | "
            f"Time: {job.elapsed_time:.2f}s | Stall: {job.data_stall_time:.2f}s | "
            f"GPU: {job.compute_time:.2f}s | Batches: {job.batches_processed} | Hits: {job.total_cache_hits} | Miss: {job.total_cache_misses}"
        )
    
    LOGGER.info("=== Aggregated Summary ===")
    LOGGER.info(
        f"Throughput: {aggreagted_throughput:.2f}/{aggregrated_peak_throughput:.2f} | "
        f"Time: {time_elapsed:.2f}s | "
        f"Stall: {aggregrated_data_stall:.2f}s | "
        f"GPU: {aggreagted_compute_time:.2f}s | "
        f"Batches: {aggreagted_batches_processed} | "
        f"Hits: {aggreagted_cache_hits} | "
        f"Misses: {aggreagted_cache_misses} | "
        f"Cache Used: {cache.max_size_used}"
    )


if __name__ == "__main__":
    # Example usage

    batch_load_time_with_cache = 0.01  # seconds
    batch_load_time_without_cache = 1.3 #seconds
    num_workers_per_job = 1
    num_prefetch_data_workers = 16
    max_batches_per_job = 500
    cache_capacity = np.inf  # infinite capacity
    
    # num_workers = [30,  13,   4,   3]  # seconds per batch for each job
    nas_gpu_times = [0.044663904,   0.104419951,   0.33606359,   0.587271165]  # seconds per batch for each job
    hpo_gpu_times = [0.104419951,   0.104419951,  0.104419951,  0.104419951]  # seconds per batch for each job
    two_job_gpu_time = [0.104419951, 0.587271165]  # seconds per batch for two jobs
    single_job_gpu_time = [0.104419951]  # seconds per batch for single job
    jobs = []

    for idx, gpu_time in enumerate(two_job_gpu_time):
        jobs.append(
            SimulatedJob(
                id=f"job_{idx+1}",
                gpu_time_per_batch=gpu_time,
                max_batches=max_batches_per_job,
                num_data_workers=num_workers_per_job,
            )
        )

    data_workers = []
    for worker_idx in range(num_prefetch_data_workers):
        data_workers.append(PrefetchDataWorker(id=worker_idx))

    cache = SimulatedCache(capacity=cache_capacity, policy="no-evict", num_jobs=len(jobs), evict_after_use=False)
    sim_start = time.perf_counter()

    run_nas_simulation(
        jobs, 
        data_workers,
        cache, 
        batch_load_time_with_cache, 
        batch_load_time_without_cache)
    sim_end = time.perf_counter()
    LOGGER.info(f"Simulation time: {sim_end - sim_start:.4f} seconds.")