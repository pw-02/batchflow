import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
cA = 0.044663904     # compute time per batch (fast job)
cB = 0.33606359      # compute time per batch (slow job)
K_total = 8000       # one epoch = 8000 batches
epochs = [1,2,3,4]  # training duration (epochs)
stall_values = [0.0, 0.1, 0.5, 1.0, 2.0, 4.0]  # shared I/O stall times (s)
batch_size_GB = 20.0 / 1024.0                  # memory per batch (GB)

# -----------------------------
# Compute peak cache usage for each epoch and stall time
# -----------------------------
results_batches = {E: [] for E in epochs}
results_GB = {E: [] for E in epochs}

for E in epochs:
    K = K_total * E
    for stall in stall_values:
        TA, TB = stall + cA, stall + cB
        total_time = K * TB
        t_sec = np.linspace(0, total_time, 1000)

        # Progress in batches
        jobA_batches = np.minimum(t_sec / TA, K)
        jobB_batches = np.minimum(t_sec / TB, K)

        # Live backlog (difference in progress)
        backlog = np.maximum(jobA_batches - jobB_batches, 0)

        # Record peak values
        peak_batches = backlog.max()
        results_batches[E].append(peak_batches)
        results_GB[E].append(peak_batches * batch_size_GB)

# -----------------------------
# Plot (two aligned subplots)
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(epochs)))

# --- Left: Max batches held in cache ---
for E, color in zip(epochs, colors):
    axes[0].plot(stall_values, results_batches[E], marker="o", lw=2.2, color=color,
                 label=f"{E} epoch{'s' if E > 1 else ''}")

axes[0].set_title("Peak Cached Batches During Training", weight="semibold", pad=10)
axes[0].set_xlabel("Data stall per batch (seconds)")
axes[0].set_ylabel("Maximum batches held in cache")
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend(title="Training duration", frameon=True)

# --- Right: Equivalent cache memory footprint ---
for E, color in zip(epochs, colors):
    axes[1].plot(stall_values, results_GB[E], marker="s", lw=2.2, color=color,
                 label=f"{E} epoch{'s' if E > 1 else ''}")

axes[1].set_title("Peak Cache Memory Usage", weight="semibold", pad=10)
axes[1].set_xlabel("Data stall per batch (seconds)")
axes[1].set_ylabel("Maximum cache size (GB)")
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend(title="Training duration", frameon=True)

# --- Overall formatting ---
fig.suptitle(
    "Peak Cache Requirement Across Data Stall Times and Training Epochs\nConcurrent ML Training Jobs",
    fontsize=14,
    weight="bold",
    y=1.04
)
plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.show()
