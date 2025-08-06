import random
from collections import deque, defaultdict

class Job:
    def __init__(self, job_id, num_partitions, processing_speed):
        self.job_id = job_id
        self.num_partitions = num_partitions
        self.processing_speed = processing_speed  # batches/sec or partition/sec
        self.processed_partitions = set()
        self.current_partition = None
        self.history = []  # (step, partition_id)
        # Optional: start at different times (simulate delay)
        self.time_offset = 0
        self.steps_completed = 0

def predict_future_partition_usage(jobs, k_steps, num_partitions):
    """Predict which partition each job will be processing in each of the next k_steps."""
    timeline = defaultdict(lambda: defaultdict(int))  # step -> partition_id -> count
    # For each job, simulate forward k_steps based on its speed
    for job in jobs:
        job_pos = job.steps_completed
        available = list(set(range(num_partitions)) - job.processed_partitions)
        # Shuffle to simulate random remaining partitions
        random.shuffle(available)
        for step in range(k_steps):
            # At each step, which partition would this job be on?
            if job_pos < len(available):
                p_id = available[job_pos]
                timeline[step][p_id] += 1
            # If done, stop contributing
            job_pos += 1
    return timeline

def select_next_partition(job, jobs, num_partitions, k_steps=10):
    # Only consider partitions not yet processed by this job
    candidates = list(set(range(num_partitions)) - job.processed_partitions)
    if not candidates:
        return None
    timeline = predict_future_partition_usage(jobs, k_steps, num_partitions)
    # For each candidate, sum overlap over lookahead window
    best_score = -1
    best_p = None
    for p in candidates:
        overlap = sum(timeline[step].get(p, 0) for step in range(k_steps))
        if overlap > best_score:
            best_score = overlap
            best_p = p
    return best_p

def simulate_jobs(num_jobs=2, num_partitions=5, k_steps=10, job_speeds=None):
    if job_speeds is None:
        job_speeds = [1.0 for _ in range(num_jobs)]
    jobs = [Job(f"job_{i}", num_partitions, job_speeds[i]) for i in range(num_jobs)]
    steps = 0
    # Randomize job order for diversity
    random.seed(42)
    # Main loop: all jobs process all partitions (epochs if you want)
    while any(len(j.processed_partitions) < num_partitions for j in jobs):
        for job in jobs:
            if job.current_partition is None and len(job.processed_partitions) < num_partitions:
                p = select_next_partition(job, jobs, num_partitions, k_steps=k_steps)
                if p is not None:
                    job.current_partition = p
                    job.processed_partitions.add(p)
                    job.history.append((steps, p))
        # Simulate jobs completing their partitions
        for job in jobs:
            if job.current_partition is not None:
                # (Here, you could advance by job.processing_speed, or by simulated time.)
                job.steps_completed += 1
                job.current_partition = None
        steps += 1
    # Print job partition order
    for job in jobs:
        print(f"{job.job_id} processed partitions: {[p for (step, p) in job.history]}")

if __name__ == "__main__":
    print("=== Dynamic Partition Assignment Example ===")
    simulate_jobs(
        num_jobs=3,         # Try more jobs for more complex patterns!
        num_partitions=5,
        k_steps=5,          # Lookahead window (tune for your workload)
        job_speeds=[1, 1, 1]  # (Speeds could change the dynamic, if you want!)
    )
