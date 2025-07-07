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
    return 0.5

def get_preprocessing_time(cache_hit: bool) -> float:
    if cache_hit:
        return 0.1
    return 0.2

# --- Job Class ---
class Job:
    def __init__(self, id: str, gpu_time_per_batch: float, batches_per_job: int, num_workers: int):
        self.id = id
        self.gpu_time_per_batch = gpu_time_per_batch
        self.batches_per_job = batches_per_job
        self.num_batches_processed = 0
        #self.prepared_batches = 0
        self.prepared_batches = deque()
        self.num_workers = num_workers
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

class TensorSocketProducer:
    def __init__(self, speed, batches_to_process: List[int]):
        self.batches_to_process = batches_to_process
        self.speed = speed
        self.delays_caused_by_cache = 0


def run_tensorsocket_simulation(
    workload: str,
    batches_per_epoch: int,
    epochs_per_job: int,
    num_partitions: int,
    num_torch_workers: int,
    hourly_compute_cost: float,
    cache_capacity: int,
    simulation_time_sec: int = None,
    max_buffer_size: int = 1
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
        )
        jobs.append(new_job)
    if cache_capacity is None or cache_capacity <= 0:
        cache = None
    else:
        cache = SharedCache(cache_capacity)

    producer = TensorSocketProducer(speed=get_data_fetch_time(cache_hit=False) + get_preprocessing_time(cache_hit=False), batches_to_process=list(range(batches_per_job)))
    event_queue = []
    event_id = 0
    # Kick off initial batch loads per worker
    for worker_idx in range(num_torch_workers):
        heapq.heappush(event_queue, (0, "worker_load_batch", event_id, (worker_idx)))
        event_id += 1

    for job in jobs:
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
            worker_idx = payload
            #check that queue/buffer is not full for any job
            if all(len(job.prepared_batches) < max_buffer_size for job in jobs) and len(producer.batches_to_process) > 0:
                # Get next batch for this worker
                next_batch = producer.batches_to_process.pop(0)
                for job in jobs:
                    if job.last_train_blocked_time is not None:
                        wait = time_elapsed - job.last_train_blocked_time
                        job.data_wait_time += wait
                        job.last_train_blocked_time = None
                        logger.debug(f"{job.id}: Waited {wait:.4f}s for data at {time_elapsed:.2f}s")
                    job.prepared_batches.append(next_batch)
                #schedule next load batch event for this worker
                heapq.heappush(event_queue, (time_elapsed + producer.speed, "worker_load_batch", event_id, (worker_idx)))
                event_id += 1
            else:
                # Queue is full, retry soon
                logger.debug(f"Queues full at {time_elapsed:.2f}s, retrying soon")
                producer.delays_caused_by_cache += 0.1
                heapq.heappush(event_queue, (time_elapsed + 0.1, "worker_load_batch", event_id, (worker_idx)))
                event_id += 1

        elif event_type == "train_batch":
            job = payload
            job: Job = job  # Ensure type is Job
            if len(job.prepared_batches) > 0 and job.num_batches_processed < job.batches_per_job:
                batch_id = job.prepared_batches.popleft()
                job.num_batches_processed += 1
                train_time = job.gpu_time_per_batch
                heapq.heappush(event_queue, (time_elapsed + train_time, "train_batch", event_id, (job)))
                event_id += 1
                logger.debug(f"{job.id}: Finished processing batch {batch_id} at {time_elapsed + train_time:.2f}s (processed {job.num_batches_processed}/{job.batches_per_job})")
                job.total_runtime = time_elapsed + train_time
            else:
                if job.last_train_blocked_time is None:
                    job.last_train_blocked_time = time_elapsed
                heapq.heappush(event_queue, (time_elapsed + 0.01, "train_batch", event_id, (job)))
                event_id += 1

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
    cache_capacity = 10 #np.inf  # Default cache capacity
    syncronized_speeds = True  # If True, all jobs run at the same speed like default CoorDL
    buffer_size = 10 # how many bacthes can eb stored wihin GPU memory?


    run_tensorsocket_simulation(
        workload=workload,
        batches_per_epoch=batches_per_epoch,
        epochs_per_job=epochs_per_job,
        num_partitions=num_partitions,
        num_torch_workers=num_torch_workers,
        hourly_compute_cost=hourly_ec2_cost,
        cache_capacity=cache_capacity,
        simulation_time_sec=simulation_time_sec,
        max_buffer_size=buffer_size

    )
