import heapq
import logging
from typing import Dict, List, Optional

from batchflow.core.batch_manager import BatchManager
from batchflow.simulation.simulated_dataset import BatchFlowSimulatedDataset
from batchflow.simulation.simulated_cache import SimulatedCache
from batchflow.simulation.simulated_dlt_job import SimulatedDLTJob as Job
from batchflow.simulation.simulation_workloads import *
from batchflow.simulation.simulation_utils import setup_logging

# --- Logging Setup ---
setup_logging()
logger = logging.getLogger(__name__)


def get_dataload_time(cache_hit: bool) -> float:
    """Return simulated dataload time depending on cache hit."""
    return 0.616472761 if cache_hit else 5.599184783


def try_cache_with_eviction(batch_manager: BatchManager, cache: SimulatedCache, job_id, batch_id, max_retries=3):
    """Attempt to insert batch into cache. If full, request eviction."""
    for _ in range(max_retries):
        did_cache, evicted_id = cache.put_batch(batch_id)
        if did_cache:
            return True
        evict_ok, evicted_id = batch_manager.handle_cache_eviction_request(job_id, batch_id)
        if evicted_id:
            logger.debug(f"Evicted {evicted_id} to insert {batch_id}")
        if not evict_ok:
            break
    return False


def schedule_initial_events(jobs: List[Job], event_queue: List, event_id_start: int, start_delays=None):
    """Push initial load + train events for each job."""
    event_id = event_id_start
    if start_delays is None:
        start_delays = [0] * len(jobs)

    for job, delay in zip(jobs, start_delays):
        # Schedule initial worker loads
        for worker_idx in range(job.num_workers):
            heapq.heappush(event_queue, (delay, "worker_load_batch", event_id, (job, None, None, worker_idx)))
            event_id += 1
        # Schedule first training step
        heapq.heappush(event_queue, (delay, "train_batch", event_id, (job,)))
        event_id += 1

    return event_id


# ---------------- Simulation ----------------
def run_disdldl_simulation(
    workload: str,
    batches_per_epoch: int,
    epochs_per_job: int,
    num_partitions: int,
    num_torch_workers: int,
    cache_capacity: int,
    simulation_time_sec: Optional[int] = None,
    lookahead: int = 0,
    simulate_ideal: bool = False,
    report_granularity: str = "job"   # "batch", "job"
):
    # --- Setup ---
    cache = SimulatedCache(cache_capacity) if cache_capacity and cache_capacity > 0 else None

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
        cache_policy="benefit_aware",
        max_sampling_lookahead=lookahead,
    )

    # Job setup
    batches_per_job = batches_per_epoch * epochs_per_job
    if isinstance(workload, str):
        job_configs: Dict = workloads[workload]
    elif callable(workload):
        job_configs = workload()
    elif isinstance(workload, dict):
        job_configs = workload
    else:
        raise ValueError(f"Invalid workload type: {type(workload)}")

    jobs: List[Job] = []
    start_delays = []
    for model_name, config in job_configs.items():
        jobs.append(
            Job(
                id=model_name,
                gpu_time_per_batch=config["gpu_time"],
                batches_per_job=batches_per_job,
                num_workers=num_torch_workers,
                max_queue=num_torch_workers * 2,
            )
        )
        batchflow.register_job(model_name)
        start_delays.append(config.get("start_delay", 0.0))

    # Initial events
    event_queue = []
    event_id = schedule_initial_events(jobs, event_queue, 0, start_delays=start_delays)

    time_elapsed = 0.0

    # ---------------- Main Event Loop ----------------
    while event_queue:
        # Pop earliest event
        time_elapsed, event_type, eid, payload = heapq.heappop(event_queue)

        # Pop all other events at the same timestamp (batch processing)
        current_events = [(event_type, eid, payload)]
        while event_queue and event_queue[0][0] == time_elapsed:
            _, et, ei, pl = heapq.heappop(event_queue)
            current_events.append((et, ei, pl))

        # Process this group of events
        for event_type, eid, payload in current_events:
            # Stop conditions
            if simulation_time_sec and time_elapsed > simulation_time_sec:
                logger.info(f"Stopped at {time_elapsed:.2f}s due to time limit.")
                return
            if all(job.is_complete for job in jobs):
                logger.info(f"Stopped at {time_elapsed:.2f}s, all jobs finished.")
                return

            # --- Worker loads a batch ---
            if event_type == "worker_load_batch":
                job, batch_id, batch_cache_status, worker_idx = payload
                job: Job = job
                if job.is_complete:
                    continue

                if job.num_batches_processed + len(job.prepared_batches) >= job.batches_per_job:
                    continue

                if len(job.prepared_batches) < job.max_queue:
                    if batch_id is None:
                        batch_id, should_cache, batch_cache_status = batchflow.assign_next_batch_to_job(
                            job.id, is_for_sim=True
                        )
                        job._batch_request_time[batch_id] = time_elapsed

                    is_cache_hit = True if simulate_ideal else (cache.get_batch(batch_id) if cache else False)

                    if not is_cache_hit and batch_cache_status != "NOT_CACHED":
                        # Optimization: schedule directly when batch will be ready
                        dataload_time = get_dataload_time(False)
                        ready_time = time_elapsed + dataload_time
                        job._batch_request_time[batch_id] = job._batch_request_time.get(batch_id, time_elapsed)
                        heapq.heappush(
                            event_queue,
                            (ready_time, "batch_ready", event_id, (job, batch_id, should_cache, worker_idx)),
                        )
                        event_id += 1
                        continue

                    # Normal load
                    dataload_time = get_dataload_time(is_cache_hit)
                    ready_time = time_elapsed + dataload_time
                    if is_cache_hit:
                        job.cache_hit_count += 1
                    else:
                        job.cache_miss_count += 1

                    heapq.heappush(
                        event_queue,
                        (ready_time, "batch_ready", event_id, (job, batch_id, should_cache, worker_idx)),
                    )
                    event_id += 1

                else:
                    # Queue full → retry later
                    heapq.heappush(event_queue, (time_elapsed + 0.1, "worker_load_batch", event_id, payload))
                    event_id += 1

            # --- Batch is ready for training ---
            elif event_type == "batch_ready":
                job, batch_id, should_cache, worker_idx = payload
                if job.is_complete:
                    continue

                request_time = job._batch_request_time.pop(batch_id, time_elapsed)
                elapsed = time_elapsed - request_time
                job.dataload_time += elapsed

                job.prepared_batches.append((batch_id, time_elapsed))

                if should_cache:
                    try_cache_with_eviction(batchflow, cache, job.id, batch_id)

                batchflow.notify_batch_consumed(job.id, batch_id, cache.exists(batch_id) if cache else False)

                if job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
                    heapq.heappush(
                        event_queue, (time_elapsed, "worker_load_batch", event_id, (job, None, None, worker_idx))
                    )
                    event_id += 1

            # --- Job trains on a batch ---
            elif event_type == "train_batch":
                job, = payload
                if job.is_complete:
                    continue

                if job.prepared_batches:
                    batch_id, batch_loaded_time = job.prepared_batches.popleft()

                    gpu_start = max(job.last_gpu_end_time, batch_loaded_time)
                    gpu_idle = max(0, batch_loaded_time - job.last_gpu_end_time)
                    gpu_end = gpu_start + job.gpu_time_per_batch

                    job.data_wait_time += gpu_idle
                    job.last_gpu_end_time = gpu_end
                    job.num_batches_processed += 1
                    job.total_runtime = gpu_end
                    job.compute_time += job.gpu_time_per_batch

                    if not job.is_complete:
                        heapq.heappush(event_queue, (gpu_end, "train_batch", event_id, (job,)))
                        event_id += 1
                else:
                    # No batch ready → retry shortly
                    heapq.heappush(event_queue, (time_elapsed + 0.01, "train_batch", event_id, (job,)))
                    event_id += 1

    # ---------------- Summary ----------------
    print("\n=== Simulation Summary ===")
    total_throughput = 0.0
    system_total_time = max((job.total_runtime for job in jobs), default=0)
    max_cache_size = getattr(cache, "max_size_used", len(cache) if cache else 0)

    for job in jobs:
        th = job.num_batches_processed / job.total_runtime if job.total_runtime > 0 else 0
        total_throughput += th
        print(f"Job {job.id} | Batches: {job.num_batches_processed} | "
              f"Time: {job.total_runtime:.2f}s | Thput: {th:.3f}/s | "
              f"Compute: {job.compute_time:.2f}s | "
              f"Dataload: {job.dataload_time:.2f}s | "
              f"Wait: {job.data_wait_time:.2f}s | "
              f"Hits: {job.cache_hit_count} | Misses: {job.cache_miss_count}")

    print("\n=== System Summary ===")
    print(f"Throughput: {total_throughput:.3f}/s | "
          f"Batches: {sum(job.num_batches_processed for job in jobs)} | "
          f"Compute: {sum(j.compute_time for j in jobs):.2f}s | "
          f"Dataload: {sum(j.dataload_time for j in jobs):.2f}s | "
          f"Stall: {sum(j.data_wait_time for j in jobs):.2f}s | "
          f"Max Cache: {max_cache_size} | "
          f"Hit Rate: {(sum(j.cache_hit_count for j in jobs) / max(1, sum(j.num_batches_processed for j in jobs)) * 100):.2f}%")


if __name__ == "__main__":
    workload = cnn_nas()
    simulation_time_sec = None
    batches_per_epoch = 40
    num_partitions = 1
    num_torch_workers = 1
    epochs_per_job = 1
    hourly_ec2_cost = 12.24
    cache_capacity = 20000
    cache_policy = "noevict"
    lookahead = 0
    run_disdldl_simulation(
        workload=workload,
        batches_per_epoch=batches_per_epoch,
        epochs_per_job=epochs_per_job,
        num_partitions=num_partitions,
        num_torch_workers=num_torch_workers,
        cache_capacity=cache_capacity,
        simulation_time_sec=simulation_time_sec,
        lookahead=lookahead,
        simulate_ideal=False
    )
