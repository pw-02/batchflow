import heapq
import logging
from typing import List, Tuple
from sim_workloads import workloads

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

# --- Delay Functions (customize as needed) ---
def get_cache_miss_delay() -> float:
    return 1.167519067 + 0.76377404

def get_cache_hit_delay() -> float:
    return 0.053807673 + 0.229358515

def get_s3_fetch_time() -> float:
    return 0.5

def get_preprocessing_time() -> float:
    return 0.1

# --- Job Class ---
class Job:
    def __init__(self, id: str, gpu_time_per_batch: float, batches_per_job: int, num_workers: int):
        self.id = id
        self.gpu_time_per_batch = gpu_time_per_batch
        self.batches_per_job = batches_per_job
        self.num_batches_processed = 0
        self.prepared_batches = 0
        self.num_workers = num_workers
        self.max_queue = num_workers * 2  # PyTorch default
        self.is_training = False
        self.total_runtime = 0.0
        # For reporting:
        self.data_wait_time = 0.0
        self.last_train_blocked_time = None  # time when job started waiting for data
    
    def __lt__(self, other):
        return self.gpu_time_per_batch < other.gpu_time_per_batch  # Compare based on speed

    @property
    def is_complete(self) -> bool:
        return self.num_batches_processed >= self.batches_per_job

# --- Simulation Function ---
def run_pytorch_training_simulation(
    workload: str,
    batches_per_epoch: int,
    epochs_per_job: int,
    num_partitions: int,
    num_torch_workers: int,
    hourly_compute_cost: float,
    simulation_time_sec: int = None,
):
    event_queue: List[Tuple[float, str, Job]] = []
    jobs: List[Job] = []

    for model_name, gpu_time_per_batch in workloads[workload].items():
        new_job = Job(
            id=model_name,
            gpu_time_per_batch=gpu_time_per_batch,
            batches_per_job=batches_per_epoch * epochs_per_job,
            num_workers=num_torch_workers
        )
        jobs.append(new_job)
        # Kick off initial batch loads per worker
        for _ in range(new_job.num_workers):
            heapq.heappush(event_queue, (0, "worker_load_batch", new_job))

    time_elapsed = 0.0
    while event_queue:
        time_elapsed, event_type, job = heapq.heappop(event_queue)
        if simulation_time_sec is not None and time_elapsed > simulation_time_sec:
            logger.info(f"Simulation stopped at {time_elapsed:.2f}s due to time limit.")
            break
        if job.is_complete:
            continue

        if event_type == "worker_load_batch":
            if job.prepared_batches < job.max_queue:
                dataload_time = get_cache_miss_delay()# get_s3_fetch_time() + get_preprocessing_time()
                heapq.heappush(event_queue, (time_elapsed + dataload_time, "batch_ready", job))
            else:
                # Try again soon if queue was full
                heapq.heappush(event_queue, (time_elapsed + 0.01, "worker_load_batch", job))

        elif event_type == "batch_ready":
            job.prepared_batches += 1
             # If job was waiting for data, record how long it waited
            if job.last_train_blocked_time is not None:
                wait = time_elapsed - job.last_train_blocked_time
                job.data_wait_time += wait
                job.last_train_blocked_time = None
                logger.debug(f"{job.id}: Waited {wait:.4f}s for data at {time_elapsed:.2f}s")
            # If main job is idle, schedule train
            if not job.is_training:
                heapq.heappush(event_queue, (time_elapsed, "train_batch", job))
            # Worker loads next batch if total batches won't exceed
            if job.num_batches_processed + job.prepared_batches < job.batches_per_job:
                heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", job))

        elif event_type == "train_batch":
            if job.prepared_batches > 0 and job.num_batches_processed < job.batches_per_job:
                job.is_training = True
                job.prepared_batches -= 1
                job.num_batches_processed += 1
                train_time = job.gpu_time_per_batch
                heapq.heappush(event_queue, (time_elapsed + train_time, "train_batch", job))
                job.total_runtime = time_elapsed + train_time
                logger.info(f"{job.id}: Processed batch {job.num_batches_processed}/{job.batches_per_job} at {time_elapsed:.2f}s"
                )
            else:
                # No batch ready; training is idle (waiting for data)
                if job.last_train_blocked_time is None:
                    job.last_train_blocked_time = time_elapsed
                job.is_training = False
                logger.info(f"{job.id}: No batches ready to train at {time_elapsed:.2f}s (waiting for data)")
            # heapq.heappush(event_queue, (time_elapsed, "worker_load_batch", job))
    # --- Summary ---
    print("\n=== Simulation Summary ===")
    system_total_time = max((job.total_runtime for job in jobs), default=0)
    total_batches = sum(job.num_batches_processed for job in jobs)
    for job in jobs:
        if job.num_batches_processed > 0:
            avg_throughput = job.num_batches_processed / job.total_runtime
        else:
            avg_throughput = 0.0
        est_cost = (job.total_runtime / 3600) * hourly_compute_cost
        print(
            f"Job {job.id} | Batches: {job.num_batches_processed} | "
            f"Total time: {job.total_runtime:.2f}s | "
            f"Avg throughput: {avg_throughput:.3f} batches/sec | "
            f"Data wait: {job.data_wait_time:.2f}s | "
            f"Est. cost: ${est_cost:.2f}"
        )
    if system_total_time > 0:
        print(
            f"\nSystem aggregate throughput: {total_batches / system_total_time:.3f} batches/sec"
        )


if __name__ == "__main__":
    workload = 'imagenet_128_nas'
    simulation_time_sec = None  # Set to a number (seconds) to limit simulation wall time
    batches_per_epoch = 391
    num_partitions = 1
    num_torch_workers = 20
    epochs_per_job = 2
    hourly_ec2_cost = 12.24

    run_pytorch_training_simulation(
        workload=workload,
        batches_per_epoch=batches_per_epoch,
        epochs_per_job=epochs_per_job,
        num_partitions=num_partitions,
        num_torch_workers=num_torch_workers,
        hourly_compute_cost=hourly_ec2_cost,
        simulation_time_sec=simulation_time_sec
    )
