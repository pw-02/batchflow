import numpy as np
import matplotlib.pyplot as plt

def main():
    # ------------------------------------------------------------
    # Simulation parameters
    # ------------------------------------------------------------
    t_resnet18 = 0.1044   # per-batch compute time (s)
    t_resnet50 = 0.3360
    training_hours = 1
    total_time = training_hours * 3600
    stall_values = np.linspace(0.0, 1.0, 11)
    batch_size_MB = 70.0
    batch_size_GB = batch_size_MB / 1024.0

    # ------------------------------------------------------------
    # Cache backlog computation
    # ------------------------------------------------------------
    peak_batches, peak_cache_GB = [], []
    time_axis = np.linspace(0, total_time, 2000)

    for stall in stall_values:
        tA, tB = t_resnet18 + stall, t_resnet50 + stall
        jobA = time_axis / tA
        jobB = time_axis / tB
        backlog = np.maximum(jobA - jobB, 0)
        peak_batches.append(backlog.max())
        peak_cache_GB.append(backlog.max() * batch_size_GB)

    # ------------------------------------------------------------
    # Shared style for both plots
    # ------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine", "Libertine", "Times"],
        "font.size": 1,
        "axes.labelsize": 13,
        "axes.linewidth": 1.1,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        # "figure.dpi": 250,
        # "pdf.fonttype": 42,  # embed fonts
        # "ps.fonttype": 42
    })

    # ------------------------------------------------------------
    # (a) Cache growth in batches/hour
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(stall_values, np.array(peak_batches) / training_hours,
            marker='o', markersize=5, lw=2.0, color='tab:blue')
    ax.set_xlabel("Data Stall per Batch (s)")
    ax.set_ylabel("Cache Growth (Batches/hour)")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()
    plt.savefig("cache_growth_batches.pdf", bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------
    # (b) Cache growth in GB/hour
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(stall_values, np.array(peak_cache_GB) / training_hours,
            marker='s', markersize=5, lw=2.0, color='tab:green')
    ax.set_xlabel("Data Stall per Batch (s)")
    ax.set_ylabel("Cache Growth (GB/hour)")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("cache_growth_gb.pdf", bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    main()
