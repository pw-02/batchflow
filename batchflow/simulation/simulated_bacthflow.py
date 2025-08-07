import heapq
import logging
from typing import Dict, List
from batchflow.core.batch_manager import BatchManager
from batchflow.simulation.simulated_dataset import BatchFlowSimulatedDataset
from batchflow.simulation.simulated_cache import SimulatedCache
from batchflow.simulation.simulated_dlt_job import SimulatedDLTJob as Job 
from batchflow.simulation.simulation_reporter import SimulationReporter
from batchflow.simulation.simulation_workloads import workloads
from batchflow.simulation.simulation_utils import (
    get_data_fetch_time,
    get_preprocessing_time,
    setup_logging,
)

# --- Logging Setup (to both file and console) ---
setup_logging()
logger = logging.getLogger(__name__)

# def schedule_initial_events(jobs: List[Job], event_queue: List, event_id_start: int):
#     event_id = event_id_start
#     for job in jobs:
#         for worker_idx in range(job.num_workers):
#             heapq.heappush(event_queue, (0, "worker_load_batch", event_id, (job, None, worker_idx)))
#             event_id += 1
#         # schedule training for the first batch
#         heapq.heappush(event_queue, (0.25, "train_batch", event_id, (job,)))
#         event_id += 1
#     return event_id


def schedule_initial_events(jobs: List[Job], event_queue: List, event_id_start: int, start_delays=None):
    event_id = event_id_start
    if start_delays is None:
        start_delays = [0 for _ in jobs]
    for job, delay in zip(jobs, start_delays):
        for worker_idx in range(job.num_workers):
            heapq.heappush(event_queue, (delay, "worker_load_batch", event_id, (job, None, worker_idx)))
            event_id += 1
        heapq.heappush(event_queue, (delay + 0.25, "train_batch", event_id, (job,)))
        event_id += 1
    return event_id


def try_cache_with_eviction(batch_manager: BatchManager, cache: SimulatedCache, job_id, batch_id, max_retries=3):
    """Try to cache, and if full, request eviction and retry."""
    for attempt in range(max_retries):
        did_cached, evicted_id = cache.put_batch(batch_id)
        if did_cached:
            return True
        # Cache is full, request eviction
        evict_ok, evicted_id = batch_manager.handle_cache_eviction_request(job_id, batch_id)
        if evicted_id:
            pass
        if not evict_ok:
            # Could not evict, bail early
            break
    return False


def run_disdldl_simulation(
    workload: str,
    batches_per_epoch: int,
    epochs_per_job: int,
    num_partitions: int,
    num_torch_workers: int,
    hourly_compute_cost: float,
    cache_capacity: int,
    simulation_time_sec: int = None,
    queue_size: int = 1,
    cache_policy = 'noevict',  # Cache eviction policy, e.g., 'LRU', 'FIFO', etc. Default is LRU
    reporter: SimulationReporter = None
):
    
    cache = SimulatedCache(cache_capacity, eviction_policy=cache_policy) if cache_capacity and cache_capacity > 0 else None
    batchflow = BatchManager(
        logger=logger,
        dataset_cfg=None,
        cache_host=None,
        cache_port=None,
        simulated_cache=cache,
        simulate_dataset=BatchFlowSimulatedDataset(
            samples_per_class=batches_per_epoch,
            batch_size=1, # Each batch is a single sample for simulation
            num_partitions=num_partitions),
        enable_dynamic_partition_scheduling= True,
        enable_exclusive_batch_selection= True,
        enable_consider_bottleneck_sensitivity= True,
        enable_remote_prefetching=False,
        )
    
    batches_per_job = batches_per_epoch * epochs_per_job
    job_configs:Dict = workloads[workload]
    jobs = []
    start_delays = []
    for model_name, config in job_configs.items():
        gpu_time = config['gpu_time']
        start_delay = config.get('start_delay', 0.0)
        jobs.append(Job(
            id=model_name,
            gpu_time_per_batch=gpu_time,
            batches_per_job=batches_per_job,
            num_workers=num_torch_workers,
            max_queue=queue_size,
        ))
        batchflow.register_job(model_name)
        start_delays.append(start_delay)
    
    event_queue = []
    event_id = schedule_initial_events(jobs, event_queue, 0, start_delays=start_delays)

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
            job, batch_id, worker_idx = payload
            job:Job = job
            if len(job.prepared_batches) < job.max_queue:
                if batch_id is None:
                     batch_id, should_cache = batchflow.assign_next_batch_to_job(job.id)
                
                reporter.batch_started(job.id, batch_id, time_elapsed)               
                is_cache_hit = cache.get_batch(batch_id) if cache else False

                logger.debug(
                    f"{job.id}: Worker {worker_idx} requests batch {batch_id} at {time_elapsed:.2f}s "
                    f"({'HIT' if is_cache_hit else 'MISS'};)"
                    f" (queue={len(job.prepared_batches)}/{job.max_queue})"
                )

                dataload_time = get_data_fetch_time(is_cache_hit) + get_preprocessing_time(is_cache_hit)
                job.cache_hit_count += 1 if is_cache_hit else 0
                job.cache_miss_count += 0 if is_cache_hit else 1
                heapq.heappush(event_queue, (time_elapsed + dataload_time, "batch_ready", event_id, (job, batch_id, should_cache, worker_idx)))
                event_id += 1
                reporter.batch_loaded(job.id, batch_id, is_cache_hit, time_elapsed + dataload_time)
            else:
                logger.debug(f"{job.id}: Worker {worker_idx} queue full (len={len(job.prepared_batches)}/{job.max_queue}) at {time_elapsed:.2f}s, retrying soon")
                heapq.heappush(event_queue, (time_elapsed + 0.1, "worker_load_batch", event_id, (job, batch_id, worker_idx)))
                event_id += 1

        elif event_type == "batch_ready":
            job, batch_id, should_cache, worker_idx = payload
            logger.debug(f"{job.id}: Worker {worker_idx}  batch {batch_id} ready at {time_elapsed:.2f}s ")
            job.prepared_batches.append((batch_id, time_elapsed))

            if should_cache:
                # cache.put_batch(batch_id)  # Add to cache
                try_cache_with_eviction(batchflow, cache, job.id, batch_id, max_retries=3)

                # logger.debug(f"{job.id}: Worker {worker_idx} cached batch {batch_id} at {time_elapsed:.2f}s")

            batchflow.notify_batch_consumed(job.id, batch_id, cache.exists(batch_id) if cache else False)

            # Worker loads next batch if total batches won't exceed
            if job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
                heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", event_id, (job, None, worker_idx)))
                event_id += 1

        elif event_type == "train_batch":
            job, = payload

            if job.prepared_batches and job.num_batches_processed < job.batches_per_job:
                batch_id, batch_loaded_time = job.prepared_batches.popleft()
                gpu_start_time = max(job.last_gpu_end_time, batch_loaded_time)
                gpu_idle_time = max(0, batch_loaded_time - job.last_gpu_end_time)
                gpu_end_time = gpu_start_time + job.gpu_time_per_batch
                job.data_wait_time += gpu_idle_time if job.num_batches_processed > 0 else 0
                reporter.batch_processed(job.id, batch_id, gpu_start_time, gpu_end_time, gpu_idle_time, len(cache) if cache else 0)
                batchflow.report_training_metrics(
                    job_id=job.id,
                    wait_for_data_time=[gpu_idle_time],
                    gpu_time=[job.gpu_time_per_batch]
                )
                job.last_gpu_end_time = gpu_end_time
                job.num_batches_processed += 1
                job.total_runtime = gpu_end_time
                heapq.heappush(event_queue, (gpu_end_time, "train_batch", event_id, (job,)))
                event_id += 1
                logger.debug(
                    f"{job.id}: Finished processing batch {batch_id} at {gpu_end_time:.2f}s (processed {job.num_batches_processed}/{job.batches_per_job})"
                )
            else:
                heapq.heappush(event_queue, (time_elapsed + 0.01, "train_batch", event_id, (job,)))
                event_id += 1
                # logger.info(f"{job.id}: No batches ready to train at {time_elapsed:.2f}s (waiting for data)")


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
        "\n=== System Summary ===\n"
        f"Aggregate throughput: {aggregate_throughput:.3f} batches/sec | "
        f"Max cache size: {max_cache_size}/{cache_capacity} | "
        f"Batches processed: {sum(job.num_batches_processed for job in jobs)} | "
        f"Cache hits: {sum(job.cache_hit_count for job in jobs)} | "
        f"\n----------------------------------------------\n"
    )
    batchflow.print_job_data_bottleneck_scores()
    reporter.finalize_job_reports()


if __name__ == "__main__":
    workload = 'imagenet_128_nas' #imagenet_128_mobilenet, 'partitioning_test', 'imagenet_128_nas', 'imagenet_128_nas_cache'
    simulation_time_sec = None  # Set to a number (seconds) to limit simulation wall time
    batches_per_epoch = 100
    num_partitions = 1
    num_torch_workers = 1
    epochs_per_job = 1
    hourly_ec2_cost = 12.24
    cache_capacity = 50  # Set to e.g. np.inf for unlimited
    queue_size = num_torch_workers * 2  # Default PyTorch DataLoader queue size
    cache_policy = 'noevict'  # Cache eviction policy, e.g., 'LRU', 'FIFO', etc. Default is LRU

    reporter = SimulationReporter(
        system_name='batchflow',
        workload=workload,
        cache_capcity=cache_capacity,
        epochs_per_job=epochs_per_job,
        batches_per_epoch=batches_per_epoch,
        num_torch_workers=num_torch_workers
    )
    run_disdldl_simulation(
        workload=workload,
        batches_per_epoch=batches_per_epoch,
        epochs_per_job=epochs_per_job,
        num_partitions=num_partitions,
        num_torch_workers=num_torch_workers,
        hourly_compute_cost=hourly_ec2_cost,
        cache_capacity=cache_capacity,
        simulation_time_sec=simulation_time_sec,
        queue_size=queue_size,
        cache_policy=cache_policy,
        reporter=reporter
    )
