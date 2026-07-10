from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


# ==================================================================
# Raw simulation results
# ==================================================================

JOB_COUNTS = np.array(
    [2, 4, 8, 16, 32, 64, 128]
)

BATCHFLOW_MEAN = np.array([
    87.87197208173956,
    91.37959074241371,
    93.46948419705411,
    94.47345470766693,
    94.20664186734732,
    94.60053158381130,
    94.51333156571181,
])

BATCHFLOW_CI95 = np.array([
    1.9752378289051105,
    1.2795598270554793,
    0.7405601685830590,
    0.5098218956127838,
    0.4315369651133112,
    0.2715298111613998,
    0.2054188616080200,
])

EQUAL_SHARE_MEAN = np.array([
    83.21960754067005,
    84.19822809872319,
    83.94719584023622,
    84.85920610515260,
    83.77541297286487,
    84.02422682849628,
    83.90307231393035,
])

EQUAL_SHARE_CI95 = np.array([
    2.2149399756838237,
    1.6366212021927742,
    1.1023695709151120,
    0.7718107261695740,
    0.6287188831470311,
    0.3869187837046255,
    0.2946365203109620,
])


# ==================================================================
# Output configuration
# ==================================================================

OUTPUT_DIRECTORY = Path(
    "figures/scalability"
)

OUTPUT_PDF = (
    OUTPUT_DIRECTORY
    / "fig_allocation_scalability.pdf"
)

OUTPUT_PNG = (
    OUTPUT_DIRECTORY
    / "fig_allocation_scalability.png"
)


# ==================================================================
# Plot style
# ==================================================================

def configure_plot_style():
    """Configure a compact publication-oriented style."""

    plt.rcParams.update({
        "font.family": "serif",

        "font.serif": [
            "Linux Libertine",
            "Libertine",
            "Times New Roman",
            "Times",
        ],

        "font.size": 7.5,

        "axes.labelsize": 7.5,
        "axes.linewidth": 0.7,

        "legend.fontsize": 6.7,

        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ==================================================================
# Plot generation
# ==================================================================

def create_plot():

    configure_plot_style()

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axis = plt.subplots(
        figsize=(3.35, 2.00)
    )

    batchflow_color = "#8c1515"
    equal_share_color = "#006d77"

    # --------------------------------------------------------------
    # Confidence intervals
    # --------------------------------------------------------------

    axis.fill_between(
        JOB_COUNTS,

        BATCHFLOW_MEAN
        - BATCHFLOW_CI95,

        BATCHFLOW_MEAN
        + BATCHFLOW_CI95,

        color=batchflow_color,

        alpha=0.12,

        linewidth=0,

        zorder=1,
    )

    axis.fill_between(
        JOB_COUNTS,

        EQUAL_SHARE_MEAN
        - EQUAL_SHARE_CI95,

        EQUAL_SHARE_MEAN
        + EQUAL_SHARE_CI95,

        color=equal_share_color,

        alpha=0.10,

        linewidth=0,

        zorder=1,
    )

    # --------------------------------------------------------------
    # Mean throughput efficiency
    # --------------------------------------------------------------

    axis.plot(
        JOB_COUNTS,
        BATCHFLOW_MEAN,

        color=batchflow_color,

        linewidth=1.55,

        marker="o",
        markersize=3.8,

        markerfacecolor="white",
        markeredgewidth=1.0,

        label="BatchFlow",

        zorder=3,
    )

    axis.plot(
        JOB_COUNTS,
        EQUAL_SHARE_MEAN,

        color=equal_share_color,

        linewidth=1.35,

        linestyle="--",

        marker="s",
        markersize=3.6,

        markerfacecolor="white",
        markeredgewidth=1.0,

        label="Equal share",

        zorder=3,
    )

    # --------------------------------------------------------------
    # Axes
    # --------------------------------------------------------------

    axis.set_xscale(
        "log",
        base=2,
    )

    axis.set_xticks(
        JOB_COUNTS
    )

    axis.set_xticklabels(
        [
            str(value)

            for value
            in JOB_COUNTS
        ]
    )

    axis.set_xlim(
        JOB_COUNTS.min(),
        JOB_COUNTS.max(),
    )

    axis.set_ylim(
        80,
        100,
    )

    axis.set_yticks(
        [
            80,
            85,
            90,
            95,
            100,
        ]
    )

    axis.yaxis.set_major_formatter(
        PercentFormatter(
            xmax=100,
            decimals=0,
        )
    )

    axis.set_xlabel(
        "Concurrent jobs"
    )

    axis.set_ylabel(
        "Throughput efficiency"
    )

    # --------------------------------------------------------------
    # Largest-scale improvement
    # --------------------------------------------------------------

    largest_scale_gain = (
        BATCHFLOW_MEAN[-1]
        - EQUAL_SHARE_MEAN[-1]
    )

    axis.annotate(
        f"+{largest_scale_gain:.1f} pp",

        xy=(
            JOB_COUNTS[-1],
            BATCHFLOW_MEAN[-1],
        ),

        xytext=(
            -8,
            9,
        ),

        textcoords="offset points",

        ha="right",
        va="bottom",

        fontsize=6.4,

        color=batchflow_color,
    )

    # --------------------------------------------------------------
    # Final styling
    # --------------------------------------------------------------

    axis.grid(
        axis="y",

        linestyle=":",

        linewidth=0.55,

        alpha=0.55,
    )

    axis.set_axisbelow(
        True
    )

    axis.tick_params(
        direction="out",

        length=2.5,

        width=0.7,
    )

    axis.spines[
        "top"
    ].set_visible(
        False
    )

    axis.spines[
        "right"
    ].set_visible(
        False
    )

    axis.legend(
        loc="lower right",

        frameon=False,

        handlelength=1.8,

        handletextpad=0.45,

        labelspacing=0.25,

        borderaxespad=0.25,
    )

    fig.tight_layout(
        pad=0.25
    )

    # --------------------------------------------------------------
    # Export
    # --------------------------------------------------------------

    fig.savefig(
        OUTPUT_PDF,

        bbox_inches="tight",

        pad_inches=0.02,

        transparent=True,
    )

    fig.savefig(
        OUTPUT_PNG,

        dpi=300,

        bbox_inches="tight",

        pad_inches=0.02,

        transparent=True,
    )

    plt.close(
        fig
    )

    print(
        f"Saved: {OUTPUT_PDF}"
    )

    print(
        f"Saved: {OUTPUT_PNG}"
    )

    print(
        "BatchFlow improvement at 128 jobs: "
        f"{largest_scale_gain:.2f} percentage points"
    )


if __name__ == "__main__":
    create_plot()