from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


# ================================================================
# Simulation parameters
# ================================================================

IMAGENET_TRAIN_SAMPLES = 1_281_167
BATCH_SIZE = 128
NUM_EPOCHS = 50

# Accelerator-side execution time per mini-batch.
RESNET18_COMPUTE_TIME_SEC = 0.10
RESNET50_COMPUTE_TIME_SEC = 0.33

# Size of one prepared mini-batch retained for reuse.
CACHED_BATCH_SIZE_MIB = 70.0

STALL_TIMES_SEC = np.linspace(0.0, 1.0, 11)

OUTPUT_DIR = Path("figures/motivation")


# ================================================================
# Formatting
# ================================================================

def throughput_formatter(value: float, _position: int) -> str:
    if abs(value - round(value)) < 1e-6:
        return f"{value:.0f}"
    return f"{value:.1f}"


def cache_formatter(value: float, _position: int) -> str:
    """
    Cache values are plotted in TB.
    """
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    if value >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}"


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Linux Libertine",
                "Libertine",
                "Times",
            ],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.linewidth": 1.0,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def format_axis(axis) -> None:
    axis.grid(
        axis="both",
        linestyle=":",
        linewidth=0.6,
        alpha=0.6,
    )
    axis.set_axisbelow(True)

    axis.tick_params(
        direction="out",
        length=3,
        width=0.8,
    )

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


# ================================================================
# Simulation
# ================================================================

def simulate() -> dict[str, np.ndarray]:
    batches_per_epoch = math.ceil(
        IMAGENET_TRAIN_SAMPLES / BATCH_SIZE
    )

    total_batches = NUM_EPOCHS * batches_per_epoch

    resnet18_batch_time = (
        RESNET18_COMPUTE_TIME_SEC + STALL_TIMES_SEC
    )

    resnet50_batch_time = (
        RESNET50_COMPUTE_TIME_SEC + STALL_TIMES_SEC
    )

    resnet18_throughput = 1.0 / resnet18_batch_time
    resnet50_throughput = 1.0 / resnet50_batch_time

    aggregate_throughput = (
        resnet18_throughput + resnet50_throughput
    )

    # ------------------------------------------------------------
    # Required cache for perfect reuse
    # ------------------------------------------------------------
    #
    # Both jobs consume the same logical sequence of mini-batches.
    #
    # ResNet-18 is the faster job. Determine how many batches
    # ResNet-50 has completed at the instant ResNet-18 completes
    # its full 50-epoch run.
    #
    # Any batches between those two progress points would have to
    # remain available if we wanted every prepared batch to be
    # perfectly reusable by the slower job.
    # ------------------------------------------------------------

    resnet18_completion_time = (
        total_batches * resnet18_batch_time
    )

    resnet50_batches_completed = (
        resnet18_completion_time
        * resnet50_throughput
    )

    resnet50_batches_completed = np.minimum(
        resnet50_batches_completed,
        total_batches,
    )

    retained_batches = np.maximum(
        total_batches - resnet50_batches_completed,
        0.0,
    )

    cached_batch_size_bytes = (
        CACHED_BATCH_SIZE_MIB * 1024**2
    )

    required_cache_tb = (
        retained_batches
        * cached_batch_size_bytes
        / 1e12
    )

    return {
        "batches_per_epoch": np.array([batches_per_epoch]),
        "total_batches": np.array([total_batches]),
        "resnet18_throughput": resnet18_throughput,
        "resnet50_throughput": resnet50_throughput,
        "aggregate_throughput": aggregate_throughput,
        "retained_batches": retained_batches,
        "required_cache_tb": required_cache_tb,
    }


# ================================================================
# Plot 1: Throughput
# ================================================================

def plot_throughput(results: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.25))

    ax.plot(
        STALL_TIMES_SEC,
        results["resnet18_throughput"],
        marker="o",
        markersize=4.5,
        linewidth=2.2,
        color="#8c1515",
        label="ResNet-18",
        zorder=3,
    )

    ax.plot(
        STALL_TIMES_SEC,
        results["resnet50_throughput"],
        marker="s",
        markersize=4.5,
        linewidth=2.2,
        color="#006d77",
        label="ResNet-50",
        zorder=3,
    )

    ax.plot(
        STALL_TIMES_SEC,
        results["aggregate_throughput"],
        marker="^",
        markersize=4.4,
        linewidth=2.0,
        linestyle="--",
        color="#444444",
        label="Aggregate",
        zorder=3,
    )

    ax.set_xlabel("Data stall time per batch (s)")
    ax.set_ylabel("Throughput (batches/s)")

    ax.set_xlim(
        STALL_TIMES_SEC.min(),
        STALL_TIMES_SEC.max(),
    )
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_formatter(
        FuncFormatter(throughput_formatter)
    )

    format_axis(ax)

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

    fig.tight_layout(pad=0.25)

    output_path = (
        OUTPUT_DIR
        / "fig_throughput_vs_load_time.pdf"
    )

    fig.savefig(
        output_path,
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# ================================================================
# Plot 2: Required cache
# ================================================================

def plot_required_cache(
    results: dict[str, np.ndarray],
) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.25))

    ax.plot(
        STALL_TIMES_SEC,
        results["required_cache_tb"],
        marker="D",
        markersize=4.5,
        linewidth=2.2,
        color="#006d77",
        label="Required cache",
        zorder=3,
    )

    ax.set_xlabel("Data stall time per batch (s)")
    ax.set_ylabel("Required cache (TB)")

    ax.set_xlim(
        STALL_TIMES_SEC.min(),
        STALL_TIMES_SEC.max(),
    )
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_formatter(
        FuncFormatter(cache_formatter)
    )

    format_axis(ax)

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

    fig.tight_layout(pad=0.25)

    output_path = (
        OUTPUT_DIR
        / "fig_required_cache_perfect_reuse.pdf"
    )

    fig.savefig(
        output_path,
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# ================================================================
# Console summary
# ================================================================

def print_summary(
    results: dict[str, np.ndarray],
) -> None:
    batches_per_epoch = int(
        results["batches_per_epoch"][0]
    )

    total_batches = int(
        results["total_batches"][0]
    )

    print("ImageNet-1K motivation simulation")
    print(
        f"  Training samples: "
        f"{IMAGENET_TRAIN_SAMPLES:,}"
    )
    print(
        f"  Batch size: "
        f"{BATCH_SIZE}"
    )
    print(
        f"  Batches per epoch: "
        f"{batches_per_epoch:,}"
    )
    print(
        f"  Epochs: "
        f"{NUM_EPOCHS}"
    )
    print(
        f"  Total batches/job: "
        f"{total_batches:,}"
    )

    for index in (
        0,
        len(STALL_TIMES_SEC) - 1,
    ):
        stall = STALL_TIMES_SEC[index]

        print(
            f"\n  Data stall = "
            f"{stall:.1f} s"
        )

        print(
            "    ResNet-18 throughput: "
            f"{results['resnet18_throughput'][index]:.2f} "
            "batches/s"
        )

        print(
            "    ResNet-50 throughput: "
            f"{results['resnet50_throughput'][index]:.2f} "
            "batches/s"
        )

        print(
            "    Aggregate throughput: "
            f"{results['aggregate_throughput'][index]:.2f} "
            "batches/s"
        )

        print(
            "    Retained batches: "
            f"{results['retained_batches'][index]:,.0f}"
        )

        print(
            "    Required cache: "
            f"{results['required_cache_tb'][index]:.2f} TB"
        )


# ================================================================
# Main
# ================================================================

def main() -> None:
    configure_plot_style()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = simulate()

    print_summary(results)

    plot_throughput(results)
    plot_required_cache(results)


if __name__ == "__main__":
    main()