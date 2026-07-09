import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def throughput_formatter(x, pos):
    """Format throughput ticks."""
    if abs(x - round(x)) < 1e-6:
        return f"{x:.0f}"
    return f"{x:.1f}"


def cache_formatter(x, pos):
    """Format cache ticks in GB/TB."""
    if x >= 1000:
        return f"{x / 1000:.1f}TB"
    return f"{x:.0f}GB"


def main():
    # ------------------------------------------------------------
    # Simulation parameters
    # ------------------------------------------------------------
    t_resnet18 = 0.10   # per-batch compute time (s)
    t_resnet50 = 0.33   # per-batch compute time (s)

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

    peak_cache_GB = []

    for load_time in load_times:
        # Per-batch time = compute time + data stall time
        t_fast = t_resnet18 + load_time
        t_slow = t_resnet50 + load_time

        thr_fast = 1.0 / t_fast
        thr_slow = 1.0 / t_slow

        throughput_18.append(thr_fast)
        throughput_50.append(thr_slow)
        throughput_total.append(thr_fast + thr_slow)

        # Cache required for perfect reuse equals the maximum progress gap
        # between the faster and slower jobs over the training window.
        peak_backlog_batches = total_time * max(thr_fast - thr_slow, 0)
        peak_cache_GB.append(peak_backlog_batches * batch_size_GB)

    throughput_18 = np.array(throughput_18)
    throughput_50 = np.array(throughput_50)
    throughput_total = np.array(throughput_total)
    peak_cache_GB = np.array(peak_cache_GB)

    # ------------------------------------------------------------
    # Shared visual style
    # ------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine", "Libertine", "Times"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.linewidth": 1.0,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # ------------------------------------------------------------
    # (A) Throughput vs. data stall time
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.5, 2.25))

    ax.plot(
        load_times,
        throughput_18,
        marker="o",
        markersize=4.5,
        linewidth=2.2,
        color="#8c1515",
        label="ResNet-18",
        zorder=3,
    )

    ax.plot(
        load_times,
        throughput_50,
        marker="s",
        markersize=4.5,
        linewidth=2.2,
        color="#006d77",
        label="ResNet-50",
        zorder=3,
    )

    ax.plot(
        load_times,
        throughput_total,
        marker="^",
        markersize=4.4,
        linewidth=2.0,
        linestyle="--",
        color="#444444",
        label="Total",
        zorder=3,
    )

    ax.set_xlabel("Data stall time per batch (s)")
    ax.set_ylabel("Throughput (batches/s)")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_formatter(FuncFormatter(throughput_formatter))

    ax.grid(axis="both", linestyle=":", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)

    ax.tick_params(direction="out", length=3, width=0.8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#3C3B3B",
        loc="upper right",
        handlelength=1.6,
        handletextpad=0.45,
        borderpad=0.35,
        labelspacing=0.25,
    )

    plt.tight_layout(pad=0.25)
    plt.savefig(
        "fig_throughput_vs_load_time1.pdf",
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )
    plt.show()
    plt.close()

    # ------------------------------------------------------------
    # (B) Required cache for perfect reuse
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.5, 2.25))

    ax.plot(
        load_times,
        peak_cache_GB,
        marker="D",
        markersize=4.5,
        linewidth=2.2,
        color="#006d77",
        label="Required cache",
        zorder=3,
    )

    ax.set_xlabel("Data stall time per batch (s)")
    ax.set_ylabel("Required cache")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_formatter(FuncFormatter(cache_formatter))

    ax.grid(axis="both", linestyle=":", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)

    ax.tick_params(direction="out", length=3, width=0.8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#3C3B3B",
        loc="upper right",
        handlelength=1.6,
        handletextpad=0.45,
        borderpad=0.35,
        labelspacing=0.25,
    )

    plt.tight_layout(pad=0.25)
    plt.savefig(
        "fig_required_cache_perfect_reuse1.pdf",
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )
    plt.show()
    plt.close()


if __name__ == "__main__":
    main()