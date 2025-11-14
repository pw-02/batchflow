import heapq
import logging
from collections import deque
from typing import Tuple
import time
import numpy as np
from batchflow.client.batchflow_client import BatchFlowClient

BATCHFLOW_ADDRESS = "localhost:50051"
DATASET_NAME = "cifar10"

# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    # datefmt="%H:%M:%S",
    handlers=[logging.FileHandler("simulation.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
)
LOGGER = logging.getLogger("simulation")

class SimulatedCache:
    def __init__(self, capacity: int, 
                 policy: str = "no-evict", 
                 num_jobs: int = 1, 
                 evict_after_use: bool = False):
        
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

        self.batches_awaiting_processing = deque()
        # self.job_worker_started = False
        self.train_started = False
        self.last_gpu_end_time = 0.0
        self.data_stall_time = 0.0
        self.compute_time = 0.0
        self.max_queue_size = num_data_workers * 2  # arbitrary buffer size

        self.consecutive_cache_poll_no_responses = 0  # for backoff logic with caching pool
    
    def cache_poll_backoff(self) -> float:
        self.consecutive_cache_poll_no_responses += 1
        return 0.1 * self.consecutive_cache_poll_no_responses

    def job_done(self) -> bool:
        return self.batches_processed >= self.max_batches
    
    def __lt__(self, other):
        return self.gpu_time_per_batch < other.gpu_time_per_batch
    
class PrefetchDataWorker:
    def __init__(self, id: int):
        self.id = id
        self.bf_client: BatchFlowClient = BatchFlowClient(BATCHFLOW_ADDRESS)
        self.backoff_time = 0.1  # seconds
        self.consecutive_no_batch_responses = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def backoff(self):
        self.consecutive_no_batch_responses += 1
        return self.backoff_time * self.consecutive_no_batch_responses
    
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

    in_flight_loads = {}
    event_queue = []
    event_id = 0
    time_elapsed = 0.0

    # -----------------------------------------------------------------
    # Job initialization
    # -----------------------------------------------------------------
    #setup jobs and initial events
    for data_worker in data_workers:
        heapq.heappush(event_queue, (0, "prefetch_fetch_batch", event_id, (data_worker,)))
        event_id += 1

    for job in jobs:
        job.bf_client = BatchFlowClient(BATCHFLOW_ADDRESS)
        job.bf_ref = job.bf_client.create_job(dataset_name=DATASET_NAME)
        for worker_idx in range(job.num_data_workers):
            heapq.heappush(event_queue, (0, "job_fetch_batch", event_id, (job, worker_idx)))
            event_id += 1

    # -----------------------------------------------------------------
    # Main simulation loop
    # -----------------------------------------------------------------
    
    while event_queue:
        # stop if all jobs are complete
        time_elapsed, event_type, _, event_data = heapq.heappop(event_queue)

        if all(job.job_done() for job in jobs):
            LOGGER.info(f"All jobs finished at t={time_elapsed:.2f}s")
            break

        # -----------------------------------------------------
        # Prefetch worker requests a batch
        # -----------------------------------------------------
        if event_type == "prefetch_fetch_batch":
            (worker,) = event_data
            resp = worker.bf_client.worker_next_batch(worker_id=f"prefetch_{worker.id}")
            if resp.message == "No more batches available":
                # Keep checking until coordinator has no work left at all
                heapq.heappush(event_queue, (time_elapsed + worker.backoff(), "prefetch_fetch_batch", event_id, (worker,)))
                event_id += 1
                continue
            
            worker.consecutive_no_batch_responses = 0  # reset backoff counter on successful fetch
            batch_id = resp.batch.batch_id
            hit = cache.get(batch_id)
            if hit:
                worker.cache_hits += 1
            else:
                worker.cache_misses += 1
            load = batch_load_time_with_cache if hit else batch_load_time_without_cache
            finish = time_elapsed + load
            in_flight_loads[batch_id] = finish
            heapq.heappush(event_queue, (finish, "prefetch_done", event_id, (worker, batch_id, hit)))
            event_id += 1
        
        elif event_type == "prefetch_done":
            worker, batch_id, hit = event_data
            inserted = cache.set(batch_id)

            worker.bf_client.worker_acknowledge_batch(
                worker_id=f"prefetch_{worker.id}",
                batch_id=batch_id,
                batch_is_cached=inserted,
                was_cache_hit=hit,
                batch_creation_time= batch_load_time_with_cache if hit else batch_load_time_without_cache
            )
            LOGGER.debug(f"{time_elapsed:.2f} | Prefetch Worker {worker.id} finished batch {batch_id} (hit={hit}, inserted={inserted})")

            # immediately ask for next batch
            heapq.heappush(event_queue, (time_elapsed, "prefetch_fetch_batch", event_id, (worker,)))
            event_id += 1

        # -----------------------------------------------------
        # Job worker requests its next batch
        # -----------------------------------------------------
        elif event_type == "job_fetch_batch":
            job, worker_idx = event_data

            if job.job_done():
                continue

            if len(job.batches_awaiting_processing) >= job.max_queue_size:
                heapq.heappush(event_queue, (time_elapsed + 0.1,"job_fetch_batch",event_id, (job, worker_idx)))
                continue

            # Request batch from coordinator
            resp = job.bf_client.job_next_batch(job_id=job.bf_ref)
            batch_id = resp.batch.batch_id
            LOGGER.debug(f"{time_elapsed:.2f} | Job {job.id} assigned batch {batch_id}")
            
            # Immediately schedule poll
            heapq.heappush(event_queue, (
                time_elapsed,
                "job_poll_batch",
                event_id,
                (job, worker_idx, batch_id, None)
            ))
            event_id += 1

        elif event_type == "job_poll_batch":
            job, worker_idx, batch_id, was_cache_hit = event_data
            # Check cache
            hit = cache.get(batch_id)

            if was_cache_hit is None:
                was_cache_hit = hit

            if hit:
                # Ready immediately
                heapq.heappush(event_queue, (time_elapsed, "job_batch_ready", event_id, (job, worker_idx, batch_id, was_cache_hit)))
                event_id += 1
                job.consecutive_cache_poll_no_responses = 0  # reset backoff counter on successful hit
            
            elif batch_id in in_flight_loads:
                # If prefetch is in progress
                remaining_ready_time = in_flight_loads[batch_id]
                heapq.heappush(event_queue, (
                    remaining_ready_time,
                    "job_batch_ready",
                    event_id,
                    (job, worker_idx, batch_id, was_cache_hit)
                ))
                event_id += 1
                job.consecutive_cache_poll_no_responses = 0  # reset backoff counter on successful hit
            else:
                # Not ready yet, poll again shortly
                heapq.heappush(event_queue, (
                    time_elapsed + job.cache_poll_backoff(),
                    "job_poll_batch",
                    event_id,
                    (job, worker_idx, batch_id, was_cache_hit)
                ))
                event_id += 1
        
        elif event_type == "job_batch_ready":
            event_data: Tuple[SimulatedJob, int, str, bool] = event_data
            job, worker_idx, batch_id, hit = event_data
            job.batches_awaiting_processing.append((batch_id, time_elapsed, hit))
            
            #TODO: Is this even needed here?
            job.bf_client.job_acknowledge_batch(
                job_id=job.bf_ref,
                batch_id=batch_id,
                batch_is_cached=hit
            )
             # Spawn next fetch if more needed
            if len(job.batches_awaiting_processing) + job.batches_processed < job.max_batches:
                heapq.heappush(event_queue, (time_elapsed, "job_fetch_batch", event_id, (job, worker_idx)))
                event_id += 1

            # Start GPU if idle
            if not job.train_started:
                job.train_started = True
                heapq.heappush(event_queue, (time_elapsed, "gpu_step", event_id, (job,)))
                event_id += 1

            LOGGER.debug(f"{time_elapsed:.2f} | Job {job.id} finished loading batch {batch_id}")

        # -----------------------------------------------------
        # GPU attempts to consume batch
        # -----------------------------------------------------
        elif event_type == "gpu_step":
            job, = event_data
            if job.job_done():
                LOGGER.info(
                    f"{time_elapsed:.2f}s | {job.id} completed {job.batches_processed} batches | "
                    f"hits={job.total_cache_hits}, misses={job.total_cache_misses}, "
                    f"stall={job.data_stall_time:.3f}s, GPU={job.compute_time:.3f}s"
                )
                job.elapsed_time = time_elapsed
                continue
              
            if not job.batches_awaiting_processing:
                heapq.heappush(event_queue, (time_elapsed + 0.01, "gpu_step", event_id, (job,)))
                event_id += 1
                continue
            
            batch_id, ready_time, hit = job.batches_awaiting_processing.popleft()
            if hit:
                job.total_cache_hits += 1
            else:
                job.total_cache_misses += 1
            
            gpu_start = max(time_elapsed, job.last_gpu_end_time, ready_time)
            stall = max(0.0, ready_time - job.last_gpu_end_time)
            job.data_stall_time += stall

            if stall > 0:
                    LOGGER.info(
                        f"{time_elapsed:.2f}s | {job.id} GPU idle for {stall:.2f}s before processing batch {batch_id}"
                    )

            gpu_end = gpu_start + job.gpu_time_per_batch
            job.last_gpu_end_time = gpu_end
            job.compute_time += job.gpu_time_per_batch

            heapq.heappush(event_queue,
                           (gpu_end, "gpu_done", event_id, (job, batch_id, hit)))
            event_id += 1
        
        # -----------------------------------------------------
        # GPU completes batch
        # -----------------------------------------------------
        elif event_type == "gpu_done":
            job, batch_id, hit = event_data
            job.batches_processed += 1
            heapq.heappush(event_queue, (time_elapsed, "gpu_step", event_id, (job,)))
            event_id += 1
            LOGGER.debug(f"{time_elapsed:.2f}s | {job.id} finished batch {batch_id} "f"({job.batches_processed}/{job.max_batches})")
            job.elapsed_time = time_elapsed
            #TODO: Check if this needed every time
            job.bf_client.report_metrics(
                job_id=job.bf_ref,
                gpu_time=job.gpu_time_per_batch,
                data_stall_time=batch_load_time_without_cache,
                was_cache_hit=False
            )

    #PRINT SUMMARY
    LOGGER.info("=== Workers Summary ===")
    total_cache_hits = 0
    total_cache_misses = 0
    for worker in data_workers:
        total_cache_hits += worker.cache_hits
        total_cache_misses += worker.cache_misses
        # LOGGER.info(
        #     f"Prefetch Worker {worker.id} | Cache Hits: {worker.cache_hits} | "
        #     f"Cache Misses: {worker.cache_misses}"
        # )
    LOGGER.info(
        f"Total Prefetch Workers: {len(data_workers)} | Cache Hits: {total_cache_hits} | "
        f"Cache Misses: {total_cache_misses}"
    )

    LOGGER.info("=== Job Summary ===")
    aggreagted_throughput = 0.0
    aggregrated_peak_throughput = 0.0
    aggregrated_data_stall = 0.0
    aggreagted_cache_hits = 0
    aggreagted_cache_misses = 0
    aggreagted_batches_processed = 0
    aggreagted_compute_time = 0.0

    for job in jobs:
        #remove first cahce miss from elapsed time to account for initial loading
        # job.elapsed_time -= batch_load_time_without_cache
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

    batch_load_time_with_cache = 0.01 # seconds
    batch_load_time_without_cache = 1.3 #seconds
    num_workers_per_job = 1
    num_prefetch_data_workers = 16
    max_batches_per_job = 500
    cache_capacity = np.inf  # infinite capacity
    
    # num_workers = [30,  13,   4,   3]  # seconds per batch for each job
    nas_gpu_times = [0.044663904, 0.104419951,   0.33606359,   0.587271165]  # seconds per batch for each job
    hpo_gpu_times = [0.104419951,   0.104419951,  0.104419951,  0.104419951]  # seconds per batch for each job
    two_job_gpu_time = [0.104419951, 0.587271165]  # seconds per batch for two jobs
    single_job_gpu_time = [0.104419951]  # seconds per batch for single job
    jobs = []

    for idx, gpu_time in enumerate(nas_gpu_times):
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