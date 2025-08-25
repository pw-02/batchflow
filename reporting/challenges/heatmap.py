# Paper-ready plot: Cache requirement vs. job speed imbalance (analytical, fast)
# Saves a vector PDF you can drop into LaTeX.

import matplotlib.pyplot as plt
import numpy as np
import matplotlib


matplotlib.rcParams.update({
   "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine"],
    "axes.labelsize": 14,
    "font.size": 14,
    "legend.fontsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.linewidth": 1.0,
    "axes.titlesize": 12,
})


# -----------------------------
# Parameters (adjust as needed)
# -----------------------------
BATCH_SIZE_MB = 70                 # size of one mini-batch in MB
EPOCH_SIZE = 1_280_000             # number of images (ImageNet-1K)
IMAGES_PER_BATCH = 128
NUM_BATCHES_PER_EPOCH = EPOCH_SIZE // IMAGES_PER_BATCH

# Plot settings
SPEED_RATIOS = np.linspace(1.0, 5.0, 20)   # slow/fast ratio (>= 1)
EPOCH_VALUES = [25, 50, 75]                # epochs to plot
OUTPUT_PDF = "cache_requirement_vs_speed_ratio.pdf"

# -----------------------------
# Core model
# -----------------------------
def peak_batches_needed_for_perfect_reuse(ratio: float, num_epochs: int) -> int:
    """
    Peak number of batches that must be concurrently retained so that every batch
    the fast job produces remains available until the slow job consumes it.

    Model two jobs over the same per-epoch batch sequence:
      - Fast per-batch time t_fast = 1
      - Slow per-batch time t_slow = ratio * t_fast, with ratio >= 1
    Let N be total batches per job across all epochs.

    At time t = N * t_fast (when the fast job finishes N batches),
    the slow job can have completed at most floor((t - t_slow)/t_slow) batches.
    The backlog (fast completed - slow completed) at that time upper-bounds
    the required concurrent retention for perfect reuse.
    """
    assert ratio >= 1.0
    t_fast = 1.0
    t_slow = ratio * t_fast
    N = NUM_BATCHES_PER_EPOCH * num_epochs

    time_fast_finishes = N * t_fast
    slow_completed = int(np.floor(max(0.0, (time_fast_finishes - t_slow) / t_slow)))
    backlog = max(1, N - slow_completed)  # at least 1 when ratio > 1
    return backlog

def batches_to_terabytes(num_batches: int) -> float:
    # MB -> TB
    return num_batches * (BATCH_SIZE_MB / (1024 * 1024))

# -----------------------------
# Generate curves and save PDF
# -----------------------------
plt.figure(figsize=(6, 3.5))
for num_epochs in EPOCH_VALUES:
    req_tb = []
    for r in SPEED_RATIOS:
        peak_batches = peak_batches_needed_for_perfect_reuse(r, num_epochs)
        req_tb.append(batches_to_terabytes(peak_batches))
    plt.plot(SPEED_RATIOS, req_tb, linewidth=2, marker='o', label=f'{num_epochs} epoch(s)')

plt.xlabel("Job Speed Ratio (slow / fast)")
plt.ylabel("Required Cache (TB)")
# plt.title("Cache Requirement vs. Job Speed Imbalance")
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(OUTPUT_PDF, bbox_inches='tight', dpi=30)
plt.show()  # uncomment to preview interactively
