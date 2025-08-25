import numpy as np
import matplotlib.pyplot as plt

# Batch and dataset parameters
BATCH_SIZE_MB = 70  # size of one batch in MB
EPOCH_SIZE = 1_280_000  # number of images in ImageNet
IMAGES_PER_BATCH = 128
NUM_BATCHES_PER_EPOCH = EPOCH_SIZE // IMAGES_PER_BATCH
NUM_EPOCHS = 1 # typical number of epochs for ImageNet training
TOTAL_BATCHES = NUM_BATCHES_PER_EPOCH * NUM_EPOCHS  # total number of batches in the dataset
# Base per-batch time for fastest job (seconds)
FASTEST_BATCH_TIME = 0.05  # arbitrary but realistic

def simulate_cache_requirement(job_speeds):
    """
    Simulate an epoch to find peak number of batches in cache for perfect reuse.
    job_speeds: list of seconds per batch for each job.
    """
    batch_first_seen = {}
    batch_last_seen = {}
    current_time = [0.0] * len(job_speeds)

    for batch_id in range(TOTAL_BATCHES):
        for j, t_per_batch in enumerate(job_speeds):
            start_time = current_time[j]
            end_time = start_time + t_per_batch
            current_time[j] = end_time

            if batch_id not in batch_first_seen:
                batch_first_seen[batch_id] = start_time
            batch_last_seen[batch_id] = max(batch_last_seen.get(batch_id, 0), end_time)

    # Sweep through events to find peak concurrency
    events = []
    for b in batch_first_seen:
        events.append((batch_first_seen[b], 1))   # enters cache
        events.append((batch_last_seen[b], -1))  # leaves cache

    events.sort()
    peak_batches = 0
    current_batches = 0
    for _, delta in events:
        current_batches += delta
        peak_batches = max(peak_batches, current_batches)

    return peak_batches

# Generate simulation results
speed_ratios = np.linspace(1.0, 5.0, 20)
cache_requirements_gb = []

for ratio in speed_ratios:
    slowest_time = FASTEST_BATCH_TIME * ratio
    peak_batches = simulate_cache_requirement([FASTEST_BATCH_TIME, slowest_time])
    cache_tb = peak_batches * (BATCH_SIZE_MB / 1024 / 1024)  # convert MB to TB
    cache_requirements_gb.append(cache_tb)

# Plot
plt.figure(figsize=(6, 4))
plt.plot(speed_ratios, cache_requirements_gb, linewidth=2, marker='o')
plt.xlabel("Job Speed Ratio (fastest / slowest)")
plt.ylabel("Required Cache for Perfect Reuse (TB)")
plt.title("Cache Requirement vs. Job Speed Divergence")
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
