import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def percent_formatter(x, pos):
    """Format throughput-efficiency ticks as percentages."""
    return f"{x:.0f}%"


def main():
    # ------------------------------------------------------------
    # Raw simulation results
    # ------------------------------------------------------------
    job_counts = np.array(
        [2, 4, 8, 16, 32, 64, 128]
    )

    batchflow_efficiency = np.array([
        87.87197208173956,
        91.37959074241371,
        93.46948419705411,
        94.47345470766693,
        94.20664186734732,
        94.60053158381130,
        94.51333156571181,
    ])

    equal_share_efficiency = np.array([
        83.21960754067005,
        84.19822809872319,
        83.94719584023622,
        84.85920610515260,
        83.77541297286487,
        84.02422682849628,
        83.90307231393035,
    ])

    # ------------------------------------------------------------
    # Shared visual style
    # ------------------------------------------------------------
    plt.rcParams.update({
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
    })

    # ------------------------------------------------------------
    # Throughput efficiency vs. concurrent jobs
    # ------------------------------------------------------------
    fig, ax = plt.subplots(
        figsize=(2.8, 2.0)
    )

    ax.plot(
        job_counts,
        batchflow_efficiency,
        marker="o",
        markersize=4.5,
        linewidth=2.2,
        color="#8c1515",
        label="BatchFlow",
        zorder=3,
    )

    ax.plot(
        job_counts,
        equal_share_efficiency,
        marker="s",
        markersize=4.5,
        linewidth=2.2,
        linestyle="--",
        color="#006d77",
        label="Equal share",
        zorder=3,
    )

    # ------------------------------------------------------------
    # Axes
    # ------------------------------------------------------------
    ax.set_xscale(
        "log",
        base=2,
    )

    ax.set_xticks(
        job_counts
    )

    ax.set_xticklabels(
        [
            str(job_count)
            for job_count in job_counts
        ]
    )

    ax.minorticks_off()

    ax.set_xlabel(
        "Concurrent jobs"
    )

    ax.set_ylabel(
        "Throughput efficiency"
    )

    ax.set_xlim(
        2,
        128,
    )

    ax.set_ylim(
        80,
        100,
    )

    ax.set_yticks(
        [80, 85, 90, 95, 100]
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(
            percent_formatter
        )
    )

    # ------------------------------------------------------------
    # Styling
    # ------------------------------------------------------------
    ax.grid(
        axis="both",
        linestyle=":",
        linewidth=0.6,
        alpha=0.6,
    )

    ax.set_axisbelow(
        True
    )

    ax.tick_params(
        direction="out",
        length=3,
        width=0.8,
    )

    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )

    ax.legend(
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#3C3B3B",
        # loc="lower right",
        handlelength=1.6,
        handletextpad=0.45,
        borderpad=0.35,
        labelspacing=0.25,
    )

    # ------------------------------------------------------------
    # Export
    # ------------------------------------------------------------
    plt.tight_layout(
        pad=0.25
    )

    plt.savefig(
        "fig_allocation_scalability.pdf",
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )

    plt.savefig(
        "fig_allocation_scalability.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )

    plt.show()
    plt.close()


if __name__ == "__main__":
    main()