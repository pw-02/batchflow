import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Simulation setup
# ------------------------------------------------------------
# Per-batch compute time (seconds)
t_resnet18 = 0.1044   # fast job
t_resnet50 = 0.3360   # slow job

# Experiment parameters
training_hours = 1
stall_values = np.linspace(0.0, 1.0, 11)   # shared I/O stall per batch (seconds)
batch_size_MB = 70.0                       # size of one preprocessed batch
batch_size_GB = batch_size_MB / 1024.0
total_time = training_hours * 3600         # total training window (seconds)

# ------------------------------------------------------------
# Compute cache backlog under varying stalls
# ------------------------------------------------------------
peak_batches = []
peak_cache_GB = []

time_axis = np.linspace(0, total_time, 2000)

for stall in stall_values:
    # Effective per-batch time including I/O stalls
    tA = t_resnet18 + stall
    tB = t_resnet50 + stall

    # Cumulative batches processed over time
    jobA_progress = time_axis / tA
    jobB_progress = time_axis / tB

    # Cache backlog: batches produced by A but not yet consumed by B
    backlog = np.maximum(jobA_progress - jobB_progress, 0)

    peak_batches.append(backlog.max())
    peak_cache_GB.append(backlog.max() * batch_size_GB)

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.linewidth": 1.2,
    "figure.dpi": 130
})

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# --- (a) Backlog in batches per hour ---
ax[0].plot(stall_values, np.array(peak_batches)/training_hours,
           marker='o', lw=2.2, color='tab:blue')
ax[0].set_xlabel("Data Stall per Batch (seconds)")
ax[0].set_ylabel("Cache Growth (Batches/hour)")
ax[0].grid(True, linestyle="--", alpha=0.5)

# --- (b) Backlog in GB per hour ---
ax[1].plot(stall_values, np.array(peak_cache_GB)/training_hours,
           marker='s', lw=2.2, color='tab:green')
ax[1].set_xlabel("Data Stall per Batch (seconds)")
ax[1].set_ylabel("Cache Growth (GB/hour)")
ax[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
