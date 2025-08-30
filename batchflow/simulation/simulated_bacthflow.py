import heapq
import logging
import time
from typing import Dict, List, Optional

from batchflow.core.batch_manager import BatchManager
from batchflow.simulation.simulated_dataset import BatchFlowSimulatedDataset
from batchflow.simulation.simulated_cache import SimulatedCache
from batchflow.simulation.simulated_dlt_job import SimulatedDLTJob as Job
from batchflow.simulation.simulation_workloads import *
from batchflow.simulation.simulation_utils import setup_logger

logger = setup_logger("simulation", "simulation.log", logging.INFO)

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
    simulate_ideal: bool = False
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

    batch_access_counter = {}
    time_elapsed = 0.0

    # Timing accumulators
    timings = {
        "heap_pop": 0.0,
        "worker_load": 0.0,
        "batch_ready": 0.0,
        "train_batch": 0.0,
    }

    # ---------------- Main Event Loop ----------------
    while event_queue:
        t0 = time.perf_counter()
        time_elapsed, event_type, eid, payload = heapq.heappop(event_queue)
        timings["heap_pop"] += time.perf_counter() - t0

        # Stop conditions
        if simulation_time_sec and time_elapsed > simulation_time_sec:
            logger.info(f"Stopped at {time_elapsed:.2f}s due to time limit.")
            break
        if all(job.is_complete for job in jobs):
            logger.info(f"Stopped at {time_elapsed:.2f}s, all jobs finished.")
            break
        

        if event_type == "worker_load_batch":
            t1 = time.perf_counter()
            job, batch_id, batch_cache_status, worker_idx = payload
            job: Job = job
            if not job.is_complete and job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
                if len(job.prepared_batches) < job.max_queue:
                    if batch_id is None:
                        batch_id, should_cache, batch_cache_status = batchflow.assign_next_batch_to_job(job.id, is_for_sim=True)
                        job._batch_request_time[batch_id] = time_elapsed

                    is_cache_hit = True if simulate_ideal else (cache.get_batch(batch_id) if cache else False)

                    if not is_cache_hit and batch_cache_status != "NOT_CACHED":
                        poll_interval = get_dataload_time(False)
                        job.cache_poll_time += poll_interval
                        heapq.heappush(
                            event_queue,
                            (time_elapsed + poll_interval, "worker_load_batch", event_id, (job, batch_id, batch_cache_status, worker_idx)),
                        )
                        event_id += 1
                    else:
                        dataload_time = get_dataload_time(is_cache_hit)
                        if is_cache_hit:
                            job.cache_hit_count += 1
                        else:
                            job.cache_miss_count += 1
                        heapq.heappush(
                            event_queue,
                            (time_elapsed + dataload_time, "batch_ready", event_id, (job, batch_id, should_cache, worker_idx)),
                        )
                        event_id += 1
            timings["worker_load"] += time.perf_counter() - t1
        elif event_type == "batch_ready":
            t2 = time.perf_counter()
            job, batch_id, should_cache, worker_idx = payload

            if not job.is_complete:
                sub_start = time.perf_counter()
                request_time = job._batch_request_time.pop(batch_id, time_elapsed)
                timings.setdefault("pop_request_time", 0.0)
                timings["pop_request_time"] += time.perf_counter() - sub_start

                sub_start = time.perf_counter()
                elapsed = time_elapsed - request_time
                job.dataload_time += elapsed
                timings.setdefault("dataload_update", 0.0)
                timings["dataload_update"] += time.perf_counter() - sub_start

                sub_start = time.perf_counter()
                job.prepared_batches.append((batch_id, time_elapsed))
                timings.setdefault("append_prepared", 0.0)
                timings["append_prepared"] += time.perf_counter() - sub_start

                if should_cache:
                    sub_start = time.perf_counter()
                    try_cache_with_eviction(batchflow, cache, job.id, batch_id)
                    timings.setdefault("try_cache_eviction", 0.0)
                    timings["try_cache_eviction"] += time.perf_counter() - sub_start

                sub_start = time.perf_counter()
            
                timings = batchflow.notify_batch_consumed(job.id, batch_id, cache.exists(batch_id) if cache else False, timings)
                timings.setdefault("notify_consumed", 0.0)
                timings["notify_consumed"] += time.perf_counter() - sub_start

                sub_start = time.perf_counter()
                if job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
                    heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", event_id, (job, None, None, worker_idx)))
                    event_id += 1
                timings.setdefault("heap_push", 0.0)
                timings["heap_push"] += time.perf_counter() - sub_start

            timings["batch_ready"] += time.perf_counter() - t2

        # elif event_type == "batch_ready":
        #     t2 = time.perf_counter()
        #     job, batch_id, should_cache, worker_idx = payload
        #     if not job.is_complete:
        #         request_time = job._batch_request_time.pop(batch_id, time_elapsed)
        #         elapsed = time_elapsed - request_time
        #         job.dataload_time += elapsed
        #         job.prepared_batches.append((batch_id, time_elapsed))
        #         if should_cache:
        #             try_cache_with_eviction(batchflow, cache, job.id, batch_id)
        #         batchflow.notify_batch_consumed(job.id, batch_id, cache.exists(batch_id) if cache else False)
        #         if job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
        #             heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", event_id, (job, None, None, worker_idx)))
        #             event_id += 1
        #     timings["batch_ready"] += time.perf_counter() - t2

        elif event_type == "train_batch":
            t3 = time.perf_counter()
            job, = payload
            if not job.is_complete:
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
                    batch_access_counter[batch_id] = batch_access_counter.get(batch_id, 0) + 1
                    batchflow.report_training_metrics(job.id, [gpu_idle], [job.gpu_time_per_batch])
                    if not job.is_complete:
                        heapq.heappush(event_queue, (gpu_end, "train_batch", event_id, (job,)))
                        event_id += 1
                else:
                    heapq.heappush(event_queue, (time_elapsed + 0.1, "train_batch", event_id, (job,)))
                    event_id += 1
            timings["train_batch"] += time.perf_counter() - t3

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
              f"Hits: {job.cache_hit_count} | Misses: {job.cache_miss_count} | "
              f"Wait: {job.data_wait_time:.2f}s | "
              f"Cache Poll: {job.cache_poll_time:.2f}s")

    print("\n=== System Summary ===")
    print(f"Throughput: {total_throughput:.3f}/s | "
          f"Batches: {sum(job.num_batches_processed for job in jobs)} | "
          f"Hits/Misses: {sum(j.cache_hit_count for j in jobs)}, {sum(j.cache_miss_count for j in jobs)} | "
          f"Stall: {sum(j.data_wait_time for j in jobs):.2f}s | "
          f"Cache Poll: {sum(j.cache_poll_time for j in jobs):.2f}s | "
          f"Max Cache: {max_cache_size} | "
          f"Hit Rate: {(sum(j.cache_hit_count for j in jobs) / max(1,sum(j.num_batches_processed for j in jobs))*100):.2f}%")

    # ---------------- Timing Report ----------------
    print("\n=== Timing Profile ===")
    total_time = sum(timings.values())
    for k, v in timings.items():
        pct = (v / total_time * 100) if total_time > 0 else 0
        print(f"{k:12s}: {v:.4f}s ({pct:.1f}%)")


if __name__ == "__main__":
    workload = cnn_nas()
    simulation_time_sec = None
    batches_per_epoch = 2000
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
