import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def thousands_formatter(x, pos):
    if x >= 1000:
        return f"{x/1000:.0f}K"
    return f"{x:.0f}"


def main():
    # ------------------------------------------------------------
    # Simulation parameters
    # ------------------------------------------------------------
    t_resnet18 = 0.10  # per-batch compute time (s)
    t_resnet50 = 0.33  # per-batch compute time (s)

    training_hours = 1
    total_time = training_hours * 3600

    # Data loading time per batch: I/O + preprocessing
    load_times = np.linspace(0.0, 1.0, 11)

    batch_size_MB = 70.0
    batch_size_GB = batch_size_MB / 1024.0

    # ------------------------------------------------------------
    # Compute throughput and required cache for perfect reuse
    # ------------------------------------------------------------
    throughput_18 = []
    throughput_50 = []
    throughput_total = []

    peak_batches = []
    peak_cache_GB = []

    time_axis = np.linspace(0, total_time, 2000)

    for load_time in load_times:
        # Simple additive model: per-batch time = compute + data loading
        t_fast = t_resnet18 + load_time
        t_slow = t_resnet50 + load_time

        thr_fast = 1.0 / t_fast
        thr_slow = 1.0 / t_slow

        throughput_18.append(thr_fast)
        throughput_50.append(thr_slow)
        throughput_total.append(thr_fast + thr_slow)

        # Progress over time
        job_fast = time_axis / t_fast
        job_slow = time_axis / t_slow

        # Progress gap = cache needed for perfect reuse
        backlog = np.maximum(job_fast - job_slow, 0)
        peak_batches.append(backlog.max())
        peak_cache_GB.append(backlog.max() * batch_size_GB)

    # ------------------------------------------------------------
    # Shared visual style
    # ------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 12.5,
        "axes.titlesize": 13,
        "axes.linewidth": 1.75,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    })

    # ------------------------------------------------------------
    # (A) Throughput vs. Data Loading Time
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.9, 2.5))

    ax.plot(
        load_times, np.array(throughput_18),
        marker='o', markersize=5.8, lw=3.2,
        color="#8c1515", label="ResNet-18"
    )
    ax.plot(
        load_times, np.array(throughput_50),
        marker='s', markersize=5.8, lw=3.2,
        color="#006d77", label="ResNet-50"
    )
    ax.plot(
        load_times, np.array(throughput_total),
        marker='^', markersize=5.4, lw=2.8, linestyle='--',
        color="#444444", label="Total"
    )

    ax.set_xlabel("Data Stall Time per Batch (s)")
    ax.set_ylabel("Throughput (batches/sec)")
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.5)
    ax.legend(frameon=True, loc="upper right", handlelength=1.8)
    ax.set_xlim(0, 1.0)
    ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))

    plt.tight_layout(pad=0.25)
    plt.savefig("fig_throughput_vs_load_time.pdf", bbox_inches="tight", transparent=True)
    plt.show()
    plt.close()

    # ------------------------------------------------------------
    # (B) Required Cache for Perfect Reuse
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.9, 2.5))

    cache_required_GB = np.array(peak_cache_GB)

    ax.plot(
        load_times, cache_required_GB,
        marker='D', markersize=5.8, lw=3.2,
        color="#006d77", label="Required Cache"
    )

    ax.set_xlabel("Data Stall Time per Batch (s)")
    ax.set_ylabel("Required Cache (GB)")
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.5)
    ax.set_xlim(0, 1.0)
    ax.tick_params(direction="out", length=4, width=0.8)
    ax.legend(frameon=True, loc="upper right", handlelength=1.6)

    plt.tight_layout(pad=0.25)
    plt.savefig("fig_required_cache_perfect_reuse.pdf", bbox_inches="tight", transparent=True)
    plt.show()
    plt.close()


if __name__ == "__main__":
    main()