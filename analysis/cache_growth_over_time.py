import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
cA = 0.104419951     # compute time per batch (fast job)
cB = 0.33606359      # compute time per batch (slow job)
training_hours = 1   # duration window
stall_values = np.linspace(0.0, 1.0, 11)   # shared I/O stall times (s)
batch_size_GB = 20.0 / 1024.0              # memory per batch (GB)

# -----------------------------
# Compute cache growth per hour (batches/hour and GB/hour)
# -----------------------------
growth_batches_per_hr = []
growth_GB_per_hr = []

total_time = training_hours * 3600  # seconds

for stall in stall_values:
    TA, TB = stall + cA, stall + cB
    t_sec = np.linspace(0, total_time, 2000)

    # Progress in batches (up to time window)
    jobA_batches = t_sec / TA
    jobB_batches = t_sec / TB

    # Live backlog (batches waiting in cache)
    backlog = np.maximum(jobA_batches - jobB_batches, 0)

    # Peak backlog over time (steady-state proxy)
    peak_batches = backlog.max()

    # Growth rates (batches/hour and GB/hour)
    growth_batches_per_hr.append(peak_batches / training_hours)
    growth_GB_per_hr.append((peak_batches * batch_size_GB) / training_hours)

# -----------------------------
# Plot results
# -----------------------------
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "axes.linewidth": 1.2,
    "figure.dpi": 130
})

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# --- Left: Cache growth rate in batches/hour ---
axes[0].plot(stall_values, growth_batches_per_hr, marker='o', lw=2.4, color='tab:blue')
axes[0].set_title("Cache Growth Rate (Batches per Hour)", weight="semibold", pad=10)
axes[0].set_xlabel("Data Stall per Batch (seconds)")
axes[0].set_ylabel("Cache growth (Batches/hour)")
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].set_ylim(0, max(growth_batches_per_hr)*1.1)

# # Annotate key points
# for x, y in zip(stall_values, growth_batches_per_hr):
#     axes[0].text(x, y + 200, f"{y:.0f}", ha="center", va="bottom", fontsize=9, color='tab:blue')

# --- Right: Cache growth rate in GB/hour ---
axes[1].plot(stall_values, growth_GB_per_hr, marker='s', lw=2.4, color='tab:green')
axes[1].set_title("Cache Growth Rate (GB per Hour)", weight="semibold", pad=10)
axes[1].set_xlabel("Data Stall per Batch (seconds)")
axes[1].set_ylabel("Cache growth (GB/hour)")
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].set_ylim(0, max(growth_GB_per_hr)*1.1)

# for x, y in zip(stall_values, growth_GB_per_hr):
#     axes[1].text(x, y + 0.02, f"{y:.2f}", ha="center", va="bottom", fontsize=9, color='tab:green')

# --- Overall formatting ---
# fig.suptitle(
#     "Steady-State Cache Growth Rate vs. Data Stall\nConcurrent ML Jobs (Eviction after both jobs access batch)",
#     fontsize=14,
#     weight="bold",
#     y=1.05
# )
plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.show()
