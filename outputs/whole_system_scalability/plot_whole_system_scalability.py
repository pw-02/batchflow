
"""
Plot whole-system scalability results from CSV.

Expected CSV columns:
    num_jobs
    num_gpus
    num_sharing_groups
    total_workers
    system
    mean_aggregate_throughput_batches_per_s

The visual style matches the HPO throughput figure:
    - 3.4 x 2.4 inch figure
    - Linux Libertine / serif fonts
    - 8 pt base font
    - 7.5 pt tick and legend fonts
    - dashed horizontal grid lines
    - matching system colors
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter


# ==================================================================
# Input and output files
# ==================================================================

INPUT_CSV = Path(
    "single_pipeline_scalability_results.csv"
)

OUTPUT_PDF = Path(
    "fig_whole_system_scalability.pdf"
)


# ==================================================================
# Labels and appearance
# ==================================================================

PYTORCH_LABEL = "PyTorch"
COORDL_LABEL = "CoorDL"
TENSORSOCKET_LABEL = "TensorSocket"
BATCHFLOW_LABEL = "BatchFlow"

SYSTEM_ORDER = [
    PYTORCH_LABEL,
    COORDL_LABEL,
    TENSORSOCKET_LABEL,
    BATCHFLOW_LABEL,
]


# Same colors as the HPO figure.
VISUAL_MAP = {
    PYTORCH_LABEL: {
        "color": "#696565",
        "marker": "^",
        "linestyle": ":",
    },
    COORDL_LABEL: {
        "color": "#6C091E",
        "marker": "D",
        "linestyle": "-.",
    },
    TENSORSOCKET_LABEL: {
        "color": "#EB9B07",
        "marker": "s",
        "linestyle": "--",
    },
    BATCHFLOW_LABEL: {
        "color": "#127A7A",
        "marker": "o",
        "linestyle": "-",
    },
}


# ==================================================================
# Matplotlib style
# ==================================================================

plt.rcParams.update({
    "font.size": 8,
    "font.family": "serif",
    "font.serif": [
        "Linux Libertine",
        "Libertine",
        "Times",
    ],
    "axes.linewidth": 1.0,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ==================================================================
# Helpers
# ==================================================================

def throughput_formatter(
    value: float,
    position: int,
) -> str:
    """
    Format y-axis values without unnecessary decimal places.
    """

    del position

    if abs(value - round(value)) < 1e-6:
        return f"{value:,.0f}"

    return f"{value:,.1f}"


def load_results(
    input_csv: Path,
) -> pd.DataFrame:
    """
    Load and validate the scalability results.
    """

    data = pd.read_csv(
        input_csv
    )

    required_columns = {
        "num_jobs",
        "system",
        "mean_aggregate_throughput_batches_per_s",
    }

    missing_columns = (
        required_columns
        - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required CSV columns: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    return data


# ==================================================================
# Plot
# ==================================================================

def create_plot(
    data: pd.DataFrame,
    output_pdf: Path,
) -> None:
    """
    Create the whole-system scalability plot.
    """

    fig, ax = plt.subplots(
        figsize=(
            3.4,
            2.4,
        )
    )

    for system in SYSTEM_ORDER:

        system_data = (
            data[
                data["system"] == system
            ]
            .sort_values(
                "num_jobs"
            )
        )

        if system_data.empty:
            raise ValueError(
                f"No rows found for system: {system}"
            )

        x_values = (
            system_data[
                "num_jobs"
            ]
            .to_numpy(
                dtype=float
            )
        )

        y_values = (
            system_data[
                "mean_aggregate_throughput_batches_per_s"
            ]
            .to_numpy(
                dtype=float
            )
        )

        style = VISUAL_MAP[
            system
        ]

        ax.plot(
            x_values,
            y_values,
            color=style[
                "color"
            ],
            marker=style[
                "marker"
            ],
            linestyle=style[
                "linestyle"
            ],
            linewidth=1.8,
            markersize=4.5,
            markeredgecolor="black",
            markeredgewidth=0.7,
            label=system,
            zorder=3,
        )

    # --------------------------------------------------------------
    # Axes
    # --------------------------------------------------------------

    job_counts = np.sort(
        data[
            "num_jobs"
        ]
        .unique()
    )

    ax.set_xscale(
        "log",
        base=2,
    )

    ax.set_xticks(
        job_counts
    )

    ax.set_xticklabels(
        [
            str(
                int(value)
            )
            for value in job_counts
        ]
    )

    ax.minorticks_off()

    ax.set_xlabel(
        "Concurrent jobs (1 GPU/job)"
    )

    ax.set_ylabel(
        "Throughput\n(batches/s)",
        labelpad=2,
    )

    # Add a small amount of padding on both sides.
    # Multiplicative padding is appropriate for a logarithmic axis.
    x_padding_factor = 1.08

    ax.set_xlim(
        job_counts.min() / x_padding_factor,
        job_counts.max() * x_padding_factor,
    )

    ax.set_ylim(
        bottom=0,
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(
            throughput_formatter
        )
    )

    # --------------------------------------------------------------
    # Grid and spines
    # --------------------------------------------------------------

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.4,
        alpha=0.7,
        zorder=0,
    )

    ax.set_axisbelow(
        True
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

    # --------------------------------------------------------------
    # Legend
    # --------------------------------------------------------------

    ax.legend(
        loc="upper left",
        frameon=True,
        ncol=2,
    )

    # --------------------------------------------------------------
    # Export
    # --------------------------------------------------------------

    fig.tight_layout()

    fig.savefig(
        output_pdf,
        bbox_inches="tight",
        pad_inches=0.01,
    )

    plt.show()

    plt.close(
        fig
    )


# ==================================================================
# Main
# ==================================================================

def main() -> None:

    data = load_results(
        input_csv=INPUT_CSV
    )

    create_plot(
        data=data,
        output_pdf=OUTPUT_PDF,
    )


if __name__ == "__main__":
    main()

