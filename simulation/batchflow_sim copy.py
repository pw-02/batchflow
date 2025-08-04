import heapq
import logging
from typing import Dict, List, Tuple
import numpy as np
from pyparsing import Optional
from sim_workloads import workloads, get_data_fetch_time, get_preprocessing_time, setup_logging
from sim_cache import SharedCache
from sim_dataset import DummyImageFolderDataset as Dataset
from sim_job import SimJob
from sim_reporter import SimReporter # your reporting class
from batchflow.core.job import DLTrainingJob as Job
# --- Logging Setup (to both file and console) ---
setup_logging()
logger = logging.getLogger(__name__)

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
    reporter: Optional[SimReporter] = None
):
    
    batches_per_job = batches_per_epoch * epochs_per_job
    





    sim_dataset = Dataset(
        samples_per_class=batches_per_epoch,
        num_classes=1,
        batch_size=1,
        num_partitions=num_partitions
    )
    manager = BatchManager(
        logger=logger,
        dataset_cfg=None,  # DatasetConfig is not used in this simulation
        cache_host=None,  # Cache host is not used in this simulation
        cache_port=None,  # Cache port is not used in this simulation
        use_cache=False,
        sim_dataset=sim_dataset  # Use the simulated dataset
    )

    batches_per_job = batches_per_epoch * epochs_per_job
    event_queue: List[Tuple[float, str, SimJob]] = []
    jobs: List[SimJob] = []
    for model_name, gpu_time_per_batch in workloads[workload].items():
        new_job = SimJob(
            id=model_name,
            gpu_time_per_batch=gpu_time_per_batch,
            batches_per_job=batches_per_job,
            num_workers=num_torch_workers,
            max_queue=queue_size
        )
        jobs.append(new_job)
    if cache_capacity is None or cache_capacity <= 0:
        cache = None
    else:
        cache = SharedCache(cache_capacity)

    event_queue: List[Tuple[float, str, int, Tuple[SimJob, int]]] = []

    event_id = 0
     # Kick off initial batch loads per worker
    
    for job in jobs:
        for worker_idx in range(job.num_workers):
            heapq.heappush(event_queue, (0, "worker_load_batch", event_id, (job, worker_idx)))
            event_id += 1
        #schedule training for the first batch
        heapq.heappush(event_queue, (1, "train_batch", event_id, (job)))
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
            job, worker_idx = payload
            job:SimJob = job  # Type hint for better readability

            if len(job.prepared_batches) < job.max_queue:
                batch_id, should_cache = manager.assign_batch_to_job(job.id)
                cache_hit = cache.get_batch(batch_id) if cache else False         
                
                logger.debug(
                    f"{job.id}: Worker {worker_idx} requests batch {batch_id} at {time_elapsed:.2f}s "
                    f"({'HIT' if cache_hit else 'MISS'};)"
                    f" (queue={len(job.prepared_batches)}/{job.max_queue})"
                )

                if cache_hit:
                    job.cache_hit_count += 1
                    dataload_time = get_data_fetch_time(cache_hit=True) + get_preprocessing_time(cache_hit=True)
                    heapq.heappush(event_queue, (time_elapsed + dataload_time, "batch_ready", event_id, (job, batch_id, False, worker_idx)))
                    event_id += 1
                else:
                    job.cache_miss_count += 1
                    dataload_time = get_data_fetch_time(cache_hit=False) + get_preprocessing_time(cache_hit=False)
                    heapq.heappush(event_queue, (time_elapsed + dataload_time, "batch_ready", event_id, (job, batch_id, True, worker_idx)))
                    event_id += 1
            else:
                # Try again soon if queue was full
                logger.debug(
                    f"{job.id}: Worker {worker_idx} queue full (len={len(job.prepared_batches)}/{job.max_queue}) at {time_elapsed:.2f}s, retrying soon"
                )
                heapq.heappush(event_queue, (time_elapsed + 0.1, "worker_load_batch", event_id, (job, batch_id, worker_idx)))
                event_id += 1

        elif event_type == "batch_ready":
            job, batch_id, should_cache, worker_idx = payload

            logger.debug(
                f"{job.id}: Worker {worker_idx}  batch {batch_id} ready at {time_elapsed:.2f}s ")

            job.prepared_batches.append(batch_id)

            if should_cache:
                logger.debug(f"{job.id}: Worker {worker_idx} cached batch {batch_id} at {time_elapsed:.2f}s")
                cache.put_batch(batch_id)  # Add to cache
            
            if job.last_train_blocked_time is not None:
                wait = time_elapsed - job.last_train_blocked_time
                job.data_wait_time += wait
                job.last_train_blocked_time = None
                logger.debug(f"{job.id}: Waited {wait:.4f}s for data at {time_elapsed:.2f}s")

            # Worker loads next batch if total batches won't exceed
            if job.num_batches_processed + len(job.prepared_batches) < job.batches_per_job:
                heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", event_id, (job, None, None, worker_idx)))
                event_id += 1

        elif event_type == "train_batch":
            job:Job = payload
            if len(job.prepared_batches) > 0 and job.num_batches_processed < job.batches_per_job:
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
                if job.last_train_blocked_time is None:
                    job.last_train_blocked_time = time_elapsed
                #schedule next training event
                heapq.heappush(event_queue, (time_elapsed + 0.01, "train_batch", event_id, (job)))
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
        "\n=== System Summary ==="
        f"\nSystem aggregate throughput: {aggregate_throughput:.3f} batches/sec | "
        f"Max cache size used: {max_cache_size}/{cache_capacity} | "
        f"Total simulation time: {system_total_time:.2f}s\n"
        f"----------------------------------------------\n"
    )

if __name__ == "__main__":
    workload = 'imagenet_128_mobilenet'
    simulation_time_sec = None  # Set to a number (seconds) to limit simulation wall time
    batches_per_epoch = 100
    num_partitions = 1
    num_torch_workers = 1
    epochs_per_job = 1
    hourly_ec2_cost = 12.24
    cache_capacity = np.inf  # Set to e.g. np.inf for unlimited
    queue_size = num_torch_workers * 2  # Default PyTorch DataLoader queue size
    cache_policy = 'noevict'  # Cache eviction policy, e.g., 'LRU', 'FIFO', etc. Default is LRU

    reporter = SimReporter(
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
