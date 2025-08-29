import heapq
import logging
from typing import Dict, List

import numpy as np
from batchflow.core.batch_manager import BatchManager
from batchflow.simulation.simulated_dataset import BatchFlowSimulatedDataset
from batchflow.simulation.simulated_cache import SimulatedCache
from batchflow.simulation.simulated_dlt_job import SimulatedDLTJob as Job
from batchflow.simulation.simulation_reporter import SimulationReporter
from batchflow.simulation.simulation_workloads import *
from batchflow.simulation.simulation_utils import setup_logging

# --- Logging Setup ---
setup_logging()
logger = logging.getLogger(__name__)

def get_dataload_time(cache_hit: bool) -> float:
    if cache_hit:
        return 0.441883589
    return 4.241130757

def schedule_initial_events(jobs: List[Job], event_queue: List, event_id_start: int, start_delays=None):
    """Push initial load + train events for each job."""
    event_id = event_id_start
    if start_delays is None:
        start_delays = [0] * len(jobs)

    for job, delay in zip(jobs, start_delays):
        # Schedule worker loads
        for worker_idx in range(job.num_workers):
            heapq.heappush(event_queue, (delay, "worker_load_batch", event_id, (job, None, None, worker_idx)))
            event_id += 1
        # Schedule first training step
        heapq.heappush(event_queue, (delay, "train_batch", event_id, (job,)))
        event_id += 1

    return event_id


def try_cache_with_eviction(batch_manager: BatchManager, cache: SimulatedCache, job_id, batch_id, max_retries=3):
    """Attempt to insert batch into cache. If full, request eviction."""
    for attempt in range(max_retries):
        did_cache, evicted_id = cache.put_batch(batch_id)
        if did_cache:
            return True
        evict_ok, evicted_id = batch_manager.handle_cache_eviction_request(job_id, batch_id)
        if evicted_id:
            logger.debug(f"Evicted {evicted_id} to insert {batch_id}")
        if not evict_ok:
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
    reporter: SimulationReporter = None,
    lookahead: int = 0,
    simulate_ideal: bool = False
):
    # --- Setup ---
    cache = SimulatedCache(cache_capacity) if cache_capacity and cache_capacity > 0 else None
    batch_access_counter = {}

    batchflow = BatchManager(
        logger=logger,
        dataset_cfg=None,
        cache_host=None,
        cache_port=None,
        simulated_cache=cache,
        simulate_dataset=BatchFlowSimulatedDataset(
            samples_per_class=batches_per_epoch,
            batch_size=1,
            num_partitions=num_partitions,
        ),
        cache_policy="benefit_aware",  # benefit_aware, LRU, etc.
        max_sampling_lookahead=lookahead,
        consider_bottleneck_sensitivity=False,
        use_remote_prefetching=False,
        use_dynamic_partition_scheduling=False,
    )

    batches_per_job = batches_per_epoch * epochs_per_job
    if isinstance(workload, str):
        job_configs: Dict = workloads[workload]
    elif callable(workload):
        job_configs: Dict = workload()
    elif isinstance(workload, dict):
        job_configs: Dict = workload
    else:
        raise ValueError(f"Invalid workload type: {type(workload)}")

    jobs: List[Job] = []
    start_delays = []
    for model_name, config in job_configs.items():
        gpu_time = config["gpu_time"]
        start_delay = config.get("start_delay", 0.0)
        jobs.append(
            Job(
                id=model_name,
                gpu_time_per_batch=gpu_time,
                batches_per_job=batches_per_job,
                num_workers=num_torch_workers,
                max_queue=queue_size,
            )
        )
        batchflow.register_job(model_name)
        start_delays.append(start_delay)

    event_queue = []
    event_id = schedule_initial_events(jobs, event_queue, 0, start_delays=start_delays)

    time_elapsed = 0.0

    # --- Main Event Loop ---
    while event_queue:
        time_elapsed, event_type, eid, payload = heapq.heappop(event_queue)

        # Stop conditions
        if simulation_time_sec is not None and time_elapsed > simulation_time_sec:
            logger.info(f"Simulation stopped at {time_elapsed:.2f}s due to time limit.")
            break
        if batches_per_job and all(job.num_batches_processed >= batches_per_job for job in jobs):
            logger.info(f"Simulation stopped at {time_elapsed:.2f}s as all jobs reached their batch limit.")
            break

        if event_type == "worker_load_batch":
            job, batch_id, batch_cache_status, worker_idx = payload

            if job.num_batches_processed + len(job.prepared_batches) >= job.batches_per_job:
                continue

            if len(job.prepared_batches) < job.max_queue:
                if batch_id is None:
                    batch_id, should_cache, batch_cache_status = batchflow.assign_next_batch_to_job(job.id, is_for_sim=True)
                    reporter.batch_started(job.id, batch_id, time_elapsed)

                if simulate_ideal and batch_cache_status in {"CACHED", "IN_PROGRESS"}:
                    is_cache_hit = True
                else:
                    is_cache_hit = cache.get_batch(batch_id) if cache else False

                # If batch is in-progress, requeue check
                if not is_cache_hit and batch_cache_status != "NOT_CACHED":
                    heapq.heappush(
                        event_queue,
                        (time_elapsed + 0.05, "worker_load_batch", event_id, (job, batch_id, batch_cache_status, worker_idx)),
                    )
                    event_id += 1
                    continue

                dataload_time = get_dataload_time(is_cache_hit)
                if is_cache_hit:
                    job.cache_hit_count += 1

                heapq.heappush(
                    event_queue,
                    (time_elapsed + dataload_time, "batch_ready", event_id, (job, batch_id, should_cache, worker_idx)),
                )
                event_id += 1
                reporter.batch_loaded(job.id, batch_id, is_cache_hit, time_elapsed + dataload_time)
            else:
                logger.debug(f"{job.id}: Worker {worker_idx} queue full ({len(job.prepared_batches)}/{job.max_queue})")
                heapq.heappush(event_queue, (time_elapsed + 0.1, "worker_load_batch", event_id, payload))
                event_id += 1

        elif event_type == "batch_ready":
            job, batch_id, should_cache, worker_idx = payload
            job.prepared_batches.append((batch_id, time_elapsed))

            if should_cache:
                try_cache_with_eviction(batchflow, cache, job.id, batch_id, max_retries=3)

            batchflow.notify_batch_consumed(job.id, batch_id, cache.exists(batch_id) if cache else False)

            if job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
                heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", event_id, (job, None, None, worker_idx)))
                event_id += 1

        elif event_type == "train_batch":
            job, = payload

            if job.prepared_batches and job.num_batches_processed < job.batches_per_job:
                batch_id, batch_loaded_time = job.prepared_batches.popleft()

                gpu_start_time = max(job.last_gpu_end_time, batch_loaded_time)
                gpu_idle_time = max(0, batch_loaded_time - job.last_gpu_end_time)
                gpu_end_time = gpu_start_time + job.gpu_time_per_batch

                # Count *all* idle time, including first-batch startup
                job.data_wait_time += gpu_idle_time

                reporter.batch_processed(
                    job.id, batch_id, gpu_start_time, gpu_end_time, gpu_idle_time, len(cache) if cache else 0
                )

                # Track per-batch access
                batch_access_counter[batch_id] = batch_access_counter.get(batch_id, 0) + 1
                if batch_access_counter[batch_id] == len(job_configs) and cache:
                    cache.remove_batch(batch_id)

                batchflow.report_training_metrics(
                    job_id=job.id,
                    wait_for_data_time=[gpu_idle_time],
                    gpu_time=[job.gpu_time_per_batch],
                )

                job.last_gpu_end_time = gpu_end_time
                job.num_batches_processed += 1
                job.total_runtime = gpu_end_time

                heapq.heappush(event_queue, (gpu_end_time, "train_batch", event_id, (job,)))
                event_id += 1
            else:
                heapq.heappush(event_queue, (time_elapsed + 0.01, "train_batch", event_id, (job,)))
                event_id += 1

    # --- Summary ---
    print("\n=== Simulation Summary ===")
    aggregate_throughput = 0.0
    system_total_time = max((job.total_runtime for job in jobs), default=0)
    max_cache_size = getattr(cache, "max_size_used", len(cache) if cache else 0)

    for job in jobs:
        job.cache_miss_count = job.num_batches_processed - job.cache_hit_count
        throughput = job.num_batches_processed / job.total_runtime if job.total_runtime > 0 else 0
        aggregate_throughput += throughput
        print(
            f"Job {job.id} | Batches: {job.num_batches_processed} | "
            f"Total time: {job.total_runtime:.2f}s | "
            f"Throughput: {throughput:.3f} batches/sec | "
            f"Cache hits: {job.cache_hit_count} | Misses: {job.cache_miss_count} | "
            f"Data wait: {job.data_wait_time:.2f}s"
        )

    print(
        "\n=== System Summary ===\n"
        f"Total job time: {sum(job.total_runtime for job in jobs):.2f}s | "
        f"Throughput: {aggregate_throughput:.3f} batches/sec | "
        f"Batches: {sum(job.num_batches_processed for job in jobs)} | "
        f"Hits/misses: {sum(job.cache_hit_count for job in jobs)}, {sum(job.cache_miss_count for job in jobs)} | "
        f"Data wait: {sum(job.data_wait_time for job in jobs):.2f}s | "
        f"Max cache size: {max_cache_size} | "
        f"Cache hits (%): {sum(job.cache_hit_count for job in jobs) / sum(job.num_batches_processed for job in jobs) * 100 if sum(job.num_batches_processed for job in jobs) > 0 else 0:.2f} | "
        
        f"\n----------------------------------------------\n"
    )
    reporter.finalize_job_reports()


if __name__ == "__main__":
    workload = shufflenet_v2_x2_0_hpo(num_jobs=20)
    simulation_time_sec = None
    batches_per_epoch = 399
    num_partitions = 1
    num_torch_workers = 4
    epochs_per_job = 1
    hourly_ec2_cost = 12.24
    cache_capacity = 20000
    queue_size = num_torch_workers * 20000
    cache_policy = "noevict"
    lookahead = 20 * num_torch_workers

    reporter = SimulationReporter(
        system_name="batchflow",
        workload=workload,
        cache_capacity=cache_capacity,
        epochs_per_job=epochs_per_job,
        batches_per_epoch=batches_per_epoch,
        num_torch_workers=num_torch_workers,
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
        reporter=reporter,
        lookahead=lookahead,
        simulate_ideal=False
    )
