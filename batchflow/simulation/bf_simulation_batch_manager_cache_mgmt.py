import heapq
import logging
from collections import deque
from typing import Tuple
import time
import numpy as np
from batchflow.client.batchflow_client import BatchFlowClient
from batchflow.core.args import DatasetConfig, CacheConfig
from batchflow.core.batch_manager import BatchManager
from batchflow.simulation.simulated_cache import SimulatedCache

# ---------------------------------------------------------------------
dataset_config: DatasetConfig = DatasetConfig(
    name='cifar10', 
    path='s3://sdl-cifar10/train', 
    type='image_folder', 
    batch_size=1, 
    num_partitions=1, 
    shuffle=True, 
    drop_last=False, 
    transform_pipeline={'resize': [32, 32], 'normalize': {'mean': [0.4914, 0.4822, 0.4465], 'std': [0.247, 0.2435, 0.2616]}, 'augmentations': [{'RandomHorizontalFlip': {}}, {'RandomCrop': {'size': 32, 'padding': 4}}]}, 
    max_sampling_lookahead=20, 
    trim_to_batches=None, 
    use_compression=True, 
    consider_bottleneck_sensitivity=False, 
    use_dynamic_partition_scheduling=False, 
    use_prefetching=True, 
    enable_cross_job_batch_reuse=True)


cache_config: CacheConfig = CacheConfig(
    use_cache=False,
    cache_host='localhost',
    cache_port=6379,
    cache_policy='mru' # options: 'lru', 'lfu', 'no-evict'
)

DATASET_NAME = dataset_config.name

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
        batch_load_time_without_cache: float,
        cache_policy: str = 'lru'
    ):

    in_flight_loads = {}
    event_queue = []
    event_id = 0
    time_elapsed = 0.0
    cache_config.cache_policy = cache_policy

    bf_manager = BatchManager(logger=LOGGER,
                              dataset_cfg=dataset_config,
                              cache_cfg=cache_config,
                              simulated_cache=cache)
    
    # -----------------------------------------------------------------
    # Job initialization
    # -----------------------------------------------------------------
    #setup jobs and initial events
    for data_worker in data_workers:
        heapq.heappush(event_queue, (0, "prefetch_fetch_batch", event_id, (data_worker,)))
        event_id += 1

    for job in jobs:
        job.bf_ref = bf_manager.register_job(dataset_name=DATASET_NAME)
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
            batch, eviction_candidates = bf_manager.select_batch_for_worker()
            
            if batch is None:
                # Keep checking until coordinator has no work left at all
                heapq.heappush(event_queue, (time_elapsed + worker.backoff(), "prefetch_fetch_batch", event_id, (worker,)))
                event_id += 1
                continue
            
            worker.consecutive_no_batch_responses = 0  # reset backoff counter on successful fetch
            batch_id = batch.batch_id
            hit = cache.get(batch_id)
            if hit:
                worker.cache_hits += 1
            else:
                worker.cache_misses += 1
            load = batch_load_time_with_cache if hit else batch_load_time_without_cache
            finish = time_elapsed + load
            in_flight_loads[batch_id] = finish
            heapq.heappush(event_queue, (finish, "prefetch_done", event_id, (worker, batch_id, hit, eviction_candidates)))
            event_id += 1
        
        elif event_type == "prefetch_done":
            worker, batch_id, hit, eviction_candidates = event_data
            inserted = cache.set(batch_id)
            batches_evicted = []

            if not inserted and eviction_candidates:
                # Try evictions in given order
                for victim in eviction_candidates:
                    # Remove victim (SimulatedCache.remove returns None → treat as bool)
                    removed = cache.remove(victim)
                    if removed:
                        batches_evicted.append(victim)

                    # Retry insert after removing each victim
                    inserted = cache.set(batch_id)
                    if inserted:
                        break

            bf_manager.mark_batch_acknowledged_by_worker(
                worker_id=f"prefetch_{worker.id}",
                batch_id=batch_id,
                batch_is_cached=inserted,
                was_cache_hit=hit,
                batch_creation_time= batch_load_time_with_cache if hit else batch_load_time_without_cache,
                evicted_batches=batches_evicted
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
            batch = bf_manager.select_batch_for_job(job_id=job.bf_ref)
            batch_id = batch.batch_id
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
            bf_manager.mark_batch_acknowledged_by_job(
                job_id=job.bf_ref,
                batch_id=batch_id,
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
                    LOGGER.debug(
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
            bf_manager.update_job_performance_metrics(
                job_id=job.bf_ref,
                gpu_time=job.gpu_time_per_batch,
                data_stall_time=batch_load_time_without_cache,
                was_cache_hit=False
            )

    #PRINT SUMMARY
    # LOGGER.info("=== Workers Summary ===")
    # total_cache_hits = 0
    # total_cache_misses = 0
    # for worker in data_workers:
    #     total_cache_hits += worker.cache_hits
    #     total_cache_misses += worker.cache_misses
    #     # LOGGER.info(
    #     #     f"Prefetch Worker {worker.id} | Cache Hits: {worker.cache_hits} | "
    #     #     f"Cache Misses: {worker.cache_misses}"
    #     # )
    # total_requests = len(jobs) * jobs[0].max_batches
    # total_cache_hits = total_requests - total_cache_misses
    # hit_rate = (total_cache_hits / total_requests) * 100 if total_requests > 0 else 0.0
    # LOGGER.info(
    #     f"Total Prefetch Workers: {len(data_workers)} | Cache Hits: {total_cache_hits} | "
    #     f"Cache Misses: {total_cache_misses} | Hit Rate: {hit_rate:.2f}%"
    # )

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
        aggegrated_hit_rate = (job.total_cache_hits / (job.total_cache_hits + job.total_cache_misses)) * 100 if (job.total_cache_hits + job.total_cache_misses) > 0 else 0.0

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

    #check if shadow cache matches actual cache
    if isinstance(cache, SimulatedCache):
        shadow_items = set(bf_manager.cache_manager.policy.list_items())
        actual_items = set(cache.list_items())
        #order both sets for comparison
        shadow_items = sorted(shadow_items)
        actual_items = sorted(actual_items)
        if shadow_items != actual_items:
            LOGGER.error("Shadow cache and actual cache contents do not match!")
        else:
            LOGGER.info("Shadow cache and actual cache contents match.")
    


if __name__ == "__main__":
    # Example usage
    batch_load_time_with_cache = 0.01 # seconds
    batch_load_time_without_cache = 1.3 #seconds
    num_workers_per_job = 1
    num_prefetch_data_workers = 16
    max_batches_per_job = 500
    cache_capacity = 200 #np.inf  # infinite capacity
    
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
    cache_policy = 'fifo'  # options: 'lru', 'mru', 'lfu', 'no-evict', 'fifo'

    run_nas_simulation(
        jobs, 
        data_workers,
        cache, 
        batch_load_time_with_cache, 
        batch_load_time_without_cache,
        cache_policy=cache_policy)
    sim_end = time.perf_counter()
    LOGGER.info(f"Simulation time: {sim_end - sim_start:.4f} seconds.")