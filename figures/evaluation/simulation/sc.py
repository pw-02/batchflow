"""
Simulation of worker-allocation scalability for BatchFlow.

The experiment asks whether BatchFlow continues to allocate a shared
pool of data workers effectively as the number of concurrent training
jobs increases.

For each job:

    compute-limited throughput =
        1 / accelerator execution time

    data-pipeline throughput =
        one-worker data rate
        x workers**parallel-scaling-exponent

    achieved throughput =
        min(
            compute-limited throughput,
            data-pipeline throughput,
        )

The plotted metric is throughput efficiency:

    achieved aggregate throughput
    --------------------------------
    maximum aggregate throughput with no data stalls

The shared worker pool grows proportionally with the workload:

    total workers =
        workers per job x number of jobs

Workers are not statically assigned to jobs. Both policies allocate
from the same shared pool.

Policies:

    BatchFlow
        Assign each additional worker to the job with the largest
        expected increase in aggregate training throughput.

    Equal share
        Divide the shared worker pool as evenly as possible among
        jobs.

Outputs:

    figures/scalability/
        fig_scalability_simulation.pdf

    figures/scalability/
        scalability_simulation_results.csv
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import csv
import heapq
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator, PercentFormatter


# ==================================================================
# Simulation configuration
# ==================================================================

RANDOM_SEED = 17

JOB_COUNTS = np.array(
    [
        2,
        4,
        8,
        16,
        32,
        64,
        128,
    ],
    dtype=int,
)

# For each job count, generate this many independent heterogeneous
# sets of concurrent jobs.
NUM_REPETITIONS = 200

# The total shared worker pool is:
#
#     WORKERS_PER_JOB x number of concurrent jobs
#
# This is a capacity ratio, not a static per-job assignment.
WORKERS_PER_JOB = 4

OUTPUT_DIRECTORY = Path(
    "figures/scalability"
)

OUTPUT_FIGURE = (
    "fig_scalability_simulation.pdf"
)

OUTPUT_CSV = (
    "scalability_simulation_results.csv"
)


# ==================================================================
# Job model
# ==================================================================

@dataclass(frozen=True)
class JobProfile:
    """
    Synthetic performance profile for one training job.

    Parameters
    ----------
    compute_time_s
        Accelerator-side execution time per mini-batch.

    one_worker_data_rate
        Mini-batches per second supplied by one data worker.

    scaling_exponent
        Parallel-scaling exponent for data workers. Values below one
        model diminishing returns from additional workers.
    """

    compute_time_s: float
    one_worker_data_rate: float
    scaling_exponent: float

    @property
    def compute_limit(self) -> float:
        """
        Maximum training throughput when the data pipeline never
        stalls.
        """

        return (
            1.0
            / self.compute_time_s
        )

    def throughput(
        self,
        num_workers: int,
    ) -> float:
        """
        Training throughput under a given worker allocation.
        """

        num_workers = int(
            num_workers
        )

        if num_workers <= 0:
            return 0.0

        data_pipeline_rate = (
            self.one_worker_data_rate
            * (
                num_workers
                ** self.scaling_exponent
            )
        )

        return float(
            min(
                self.compute_limit,
                data_pipeline_rate,
            )
        )


# ==================================================================
# Synthetic workload generation
# ==================================================================

def generate_workload(
    num_jobs: int,
    rng: np.random.Generator,
) -> list[JobProfile]:
    """
    Generate one heterogeneous set of concurrent jobs.

    Replace these distributions with values fitted to measured job
    profiles before treating the numerical results as representative
    of a deployment.

    Current synthetic ranges:

        accelerator execution time:
            0.05--0.40 seconds per mini-batch

        worker-scaling exponent:
            0.72--0.95

        approximate workers needed to remove data stalls:
            1.5--12 workers
    """

    num_jobs = int(
        num_jobs
    )

    # --------------------------------------------------------------
    # Accelerator-side execution times
    # --------------------------------------------------------------

    compute_times = np.exp(
        rng.uniform(
            low=np.log(0.05),
            high=np.log(0.40),
            size=num_jobs,
        )
    )

    # --------------------------------------------------------------
    # Diminishing parallel-scaling behavior
    # --------------------------------------------------------------

    scaling_exponents = rng.uniform(
        low=0.72,
        high=0.95,
        size=num_jobs,
    )

    # --------------------------------------------------------------
    # Approximate worker demand
    # --------------------------------------------------------------

    target_saturation_workers = rng.choice(
        np.array(
            [
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                8.0,
                12.0,
            ],
            dtype=float,
        ),
        size=num_jobs,
        p=np.array(
            [
                0.08,
                0.15,
                0.18,
                0.20,
                0.18,
                0.13,
                0.08,
            ],
            dtype=float,
        ),
    )

    # --------------------------------------------------------------
    # Infer one-worker data rates
    # --------------------------------------------------------------

    compute_limits = (
        1.0
        / compute_times
    )

    one_worker_data_rates = (
        compute_limits
        / (
            target_saturation_workers
            ** scaling_exponents
        )
    )

    # Add modest variation around the target worker demand.
    one_worker_data_rates *= rng.lognormal(
        mean=0.0,
        sigma=0.08,
        size=num_jobs,
    )

    return [
        JobProfile(
            compute_time_s=float(
                compute_time
            ),
            one_worker_data_rate=float(
                one_worker_rate
            ),
            scaling_exponent=float(
                scaling_exponent
            ),
        )
        for (
            compute_time,
            one_worker_rate,
            scaling_exponent,
        )
        in zip(
            compute_times,
            one_worker_data_rates,
            scaling_exponents,
        )
    ]


# ==================================================================
# Allocation policies
# ==================================================================

def marginal_throughput_gain(
    job: JobProfile,
    current_workers: int,
) -> float:
    """
    Return the throughput increase from assigning one additional
    worker to a job.
    """

    current_workers = int(
        current_workers
    )

    return float(
        job.throughput(
            current_workers
            + 1
        )
        - job.throughput(
            current_workers
        )
    )


def allocate_batchflow(
    jobs: list[JobProfile],
    total_workers: int,
) -> np.ndarray:
    """
    BatchFlow-style throughput-aware allocation.

    Assign each worker to the job with the largest current marginal
    throughput gain.

    A heap keeps the allocation overhead approximately:

        O(total workers x log(number of jobs))
    """

    num_jobs = len(
        jobs
    )

    total_workers = int(
        total_workers
    )

    allocations = np.zeros(
        num_jobs,
        dtype=np.int64,
    )

    # heapq is a minimum heap. Negate gains so the largest gain is
    # selected first.
    gain_heap: list[
        tuple[
            float,
            int,
        ]
    ] = []

    for job_index, job in enumerate(
        jobs
    ):

        initial_gain = (
            marginal_throughput_gain(
                job=job,
                current_workers=0,
            )
        )

        heapq.heappush(
            gain_heap,
            (
                -float(
                    initial_gain
                ),
                int(
                    job_index
                ),
            ),
        )

    for _ in range(
        total_workers
    ):

        _, selected_job = heapq.heappop(
            gain_heap
        )

        # Explicit conversion avoids invalid NumPy indices if the
        # index is ever returned as a NumPy scalar.
        selected_job = int(
            selected_job
        )

        allocations[
            selected_job
        ] += 1

        updated_gain = (
            marginal_throughput_gain(
                job=jobs[
                    selected_job
                ],
                current_workers=int(
                    allocations[
                        selected_job
                    ]
                ),
            )
        )

        heapq.heappush(
            gain_heap,
            (
                -float(
                    updated_gain
                ),
                int(
                    selected_job
                ),
            ),
        )

    return allocations


def allocate_equal_share(
    jobs: list[JobProfile],
    total_workers: int,
) -> np.ndarray:
    """
    Divide the shared worker pool as evenly as possible among jobs.
    """

    num_jobs = len(
        jobs
    )

    total_workers = int(
        total_workers
    )

    workers_per_job = (
        total_workers
        // num_jobs
    )

    remaining_workers = (
        total_workers
        % num_jobs
    )

    allocations = np.full(
        num_jobs,
        workers_per_job,
        dtype=np.int64,
    )

    allocations[
        :remaining_workers
    ] += 1

    return allocations


# ==================================================================
# Metrics
# ==================================================================

def aggregate_throughput(
    jobs: list[JobProfile],
    allocations: np.ndarray,
) -> float:
    """
    Sum achieved training throughput across all jobs.
    """

    return float(
        sum(
            job.throughput(
                int(
                    num_workers
                )
            )
            for (
                job,
                num_workers,
            )
            in zip(
                jobs,
                allocations,
            )
        )
    )


def compute_limited_aggregate_throughput(
    jobs: list[JobProfile],
) -> float:
    """
    Sum the accelerator-side throughput limits of all jobs.
    """

    return float(
        sum(
            job.compute_limit
            for job in jobs
        )
    )


def throughput_efficiency(
    jobs: list[JobProfile],
    allocations: np.ndarray,
) -> float:
    """
    Aggregate throughput as a percentage of the maximum aggregate
    throughput possible if no job experienced data stalls.
    """

    achieved_throughput = (
        aggregate_throughput(
            jobs=jobs,
            allocations=allocations,
        )
    )

    maximum_throughput = (
        compute_limited_aggregate_throughput(
            jobs=jobs
        )
    )

    return float(
        100.0
        * achieved_throughput
        / maximum_throughput
    )


# ==================================================================
# Statistics
# ==================================================================

def mean_and_ci95(
    values: list[float],
) -> tuple[
    float,
    float,
]:
    """
    Return the arithmetic mean and a normal-approximation 95%
    confidence interval.
    """

    values_array = np.asarray(
        values,
        dtype=float,
    )

    if values_array.size < 2:
        raise ValueError(
            "At least two repetitions are required to compute "
            "a confidence interval."
        )

    mean_value = float(
        np.mean(
            values_array
        )
    )

    standard_error = float(
        np.std(
            values_array,
            ddof=1,
        )
        / np.sqrt(
            values_array.size
        )
    )

    return (
        mean_value,
        1.96
        * standard_error,
    )


# ==================================================================
# Simulation
# ==================================================================

def run_simulation():
    """
    Run both allocation policies over all job counts.
    """

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    policy_functions: dict[
        str,
        Callable[
            [
                list[JobProfile],
                int,
            ],
            np.ndarray,
        ],
    ] = {
        "BatchFlow": (
            allocate_batchflow
        ),
        "Equal share": (
            allocate_equal_share
        ),
    }

    efficiency_samples = {
        policy_name: {
            int(
                num_jobs
            ): []
            for num_jobs in JOB_COUNTS
        }
        for policy_name in policy_functions
    }

    batchflow_runtime_samples = {
        int(
            num_jobs
        ): []
        for num_jobs in JOB_COUNTS
    }

    for num_jobs_value in JOB_COUNTS:

        num_jobs = int(
            num_jobs_value
        )

        total_workers = (
            WORKERS_PER_JOB
            * num_jobs
        )

        for _ in range(
            NUM_REPETITIONS
        ):

            jobs = generate_workload(
                num_jobs=num_jobs,
                rng=rng,
            )

            for (
                policy_name,
                allocation_function,
            ) in policy_functions.items():

                start_time = (
                    time.perf_counter()
                )

                allocations = (
                    allocation_function(
                        jobs=jobs,
                        total_workers=(
                            total_workers
                        ),
                    )
                )

                elapsed_ms = (
                    time.perf_counter()
                    - start_time
                ) * 1000.0

                if policy_name == "BatchFlow":

                    batchflow_runtime_samples[
                        num_jobs
                    ].append(
                        elapsed_ms
                    )

                efficiency = (
                    throughput_efficiency(
                        jobs=jobs,
                        allocations=allocations,
                    )
                )

                efficiency_samples[
                    policy_name
                ][
                    num_jobs
                ].append(
                    efficiency
                )

    return (
        efficiency_samples,
        batchflow_runtime_samples,
    )


# ==================================================================
# Result summarization
# ==================================================================

def summarize_results(
    efficiency_samples,
    batchflow_runtime_samples,
):
    """
    Compute means and 95% confidence intervals.
    """

    summary = {}

    for (
        policy_name,
        results_by_job_count,
    ) in efficiency_samples.items():

        summary[
            policy_name
        ] = {}

        for (
            num_jobs,
            values,
        ) in results_by_job_count.items():

            mean_value, ci95 = (
                mean_and_ci95(
                    values
                )
            )

            summary[
                policy_name
            ][
                num_jobs
            ] = {
                "mean": (
                    mean_value
                ),
                "ci95": (
                    ci95
                ),
            }

    runtime_summary = {}

    for (
        num_jobs,
        values,
    ) in batchflow_runtime_samples.items():

        mean_value, ci95 = (
            mean_and_ci95(
                values
            )
        )

        runtime_summary[
            num_jobs
        ] = {
            "mean": (
                mean_value
            ),
            "ci95": (
                ci95
            ),
        }

    return (
        summary,
        runtime_summary,
    )


# ==================================================================
# CSV export
# ==================================================================

def write_summary_csv(
    summary,
    runtime_summary,
    output_path: Path,
):
    """
    Write summarized simulation results to a CSV file.
    """

    with output_path.open(
        mode="w",
        newline="",
        encoding="utf-8",
    ) as output_file:

        writer = csv.writer(
            output_file
        )

        writer.writerow(
            [
                "num_jobs",
                "total_workers",
                "policy",
                "mean_efficiency_percent",
                "ci95_efficiency_percent",
                "mean_allocator_runtime_ms",
                "ci95_allocator_runtime_ms",
            ]
        )

        for num_jobs_value in JOB_COUNTS:

            num_jobs = int(
                num_jobs_value
            )

            for (
                policy_name,
                policy_results,
            ) in summary.items():

                efficiency_result = (
                    policy_results[
                        num_jobs
                    ]
                )

                if policy_name == "BatchFlow":

                    runtime_result = (
                        runtime_summary[
                            num_jobs
                        ]
                    )

                    mean_runtime = (
                        runtime_result[
                            "mean"
                        ]
                    )

                    runtime_ci95 = (
                        runtime_result[
                            "ci95"
                        ]
                    )

                else:

                    mean_runtime = ""
                    runtime_ci95 = ""

                writer.writerow(
                    [
                        num_jobs,
                        (
                            WORKERS_PER_JOB
                            * num_jobs
                        ),
                        policy_name,
                        (
                            efficiency_result[
                                "mean"
                            ]
                        ),
                        (
                            efficiency_result[
                                "ci95"
                            ]
                        ),
                        mean_runtime,
                        runtime_ci95,
                    ]
                )


# ==================================================================
# Plot style
# ==================================================================

def configure_plot_style():
    """
    Configure a compact publication-oriented plot style.
    """

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Linux Libertine O",
                "Linux Libertine",
                "Libertine",
                "Times New Roman",
                "Times",
                "DejaVu Serif",
            ],
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.linewidth": 0.7,
            "legend.fontsize": 7.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


# ==================================================================
# Plot generation
# ==================================================================

def create_scalability_plot(
    summary,
    output_path: Path,
):
    """
    Create a compact, single-column scalability figure.
    """

    configure_plot_style()

    figure, axis = plt.subplots(
        figsize=(
            3.35,
            2.05,
        )
    )

    policy_styles = {
        "BatchFlow": {
            "color": "#8C1515",
            "marker": "o",
            "linestyle": "-",
            "linewidth": 1.6,
            "markersize": 3.8,
            "zorder": 4,
        },
        "Equal share": {
            "color": "#3B718F",
            "marker": "s",
            "linestyle": "--",
            "linewidth": 1.4,
            "markersize": 3.5,
            "zorder": 3,
        },
    }

    x_values = np.asarray(
        JOB_COUNTS,
        dtype=float,
    )

    all_lower_bounds = []

    for policy_name in [
        "BatchFlow",
        "Equal share",
    ]:

        policy_results = (
            summary[
                policy_name
            ]
        )

        means = np.array(
            [
                policy_results[
                    int(
                        num_jobs
                    )
                ][
                    "mean"
                ]
                for num_jobs in JOB_COUNTS
            ],
            dtype=float,
        )

        confidence_intervals = np.array(
            [
                policy_results[
                    int(
                        num_jobs
                    )
                ][
                    "ci95"
                ]
                for num_jobs in JOB_COUNTS
            ],
            dtype=float,
        )

        style = (
            policy_styles[
                policy_name
            ]
        )

        lower_bound = (
            means
            - confidence_intervals
        )

        upper_bound = (
            means
            + confidence_intervals
        )

        all_lower_bounds.extend(
            lower_bound.tolist()
        )

        axis.fill_between(
            x_values,
            lower_bound,
            upper_bound,
            color=style[
                "color"
            ],
            alpha=0.10,
            linewidth=0,
            zorder=1,
        )

        axis.plot(
            x_values,
            means,
            label=policy_name,
            color=style[
                "color"
            ],
            marker=style[
                "marker"
            ],
            linestyle=style[
                "linestyle"
            ],
            linewidth=style[
                "linewidth"
            ],
            markersize=style[
                "markersize"
            ],
            markerfacecolor="white",
            markeredgewidth=0.9,
            zorder=style[
                "zorder"
            ],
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
            str(
                int(
                    num_jobs
                )
            )
            for num_jobs in JOB_COUNTS
        ]
    )

    axis.set_xlim(
        JOB_COUNTS.min(),
        JOB_COUNTS.max(),
    )

    minimum_value = min(
        all_lower_bounds
    )

    y_minimum = max(
        0.0,
        5.0
        * np.floor(
            (
                minimum_value
                - 2.0
            )
            / 5.0
        ),
    )

    axis.set_ylim(
        y_minimum,
        101.0,
    )

    axis.yaxis.set_major_locator(
        MultipleLocator(
            5
        )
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
    # Styling
    # --------------------------------------------------------------

    axis.grid(
        axis="y",
        linestyle=":",
        linewidth=0.55,
        alpha=0.65,
    )

    axis.set_axisbelow(
        True
    )

    axis.tick_params(
        axis="both",
        direction="out",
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
        handlelength=2.0,
        handletextpad=0.45,
        borderaxespad=0.2,
        labelspacing=0.25,
    )

    # --------------------------------------------------------------
    # Annotate the difference at the largest scale
    # --------------------------------------------------------------

    largest_job_count = int(
        JOB_COUNTS[-1]
    )

    batchflow_at_largest_scale = (
        summary[
            "BatchFlow"
        ][
            largest_job_count
        ][
            "mean"
        ]
    )

    equal_share_at_largest_scale = (
        summary[
            "Equal share"
        ][
            largest_job_count
        ][
            "mean"
        ]
    )

    improvement = (
        batchflow_at_largest_scale
        - equal_share_at_largest_scale
    )

    annotation_y = min(
        99.0,
        batchflow_at_largest_scale
        + 2.0,
    )

    axis.annotate(
        f"+{improvement:.1f} pp",
        xy=(
            largest_job_count,
            batchflow_at_largest_scale,
        ),
        xytext=(
            -5,
            8,
        ),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=6.5,
        color=policy_styles[
            "BatchFlow"
        ][
            "color"
        ],
        annotation_clip=False,
    )

    figure.tight_layout(
        pad=0.25
    )

    figure.savefig(
        output_path,
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )

    plt.close(
        figure
    )


# ==================================================================
# Console output
# ==================================================================

def print_summary(
    summary,
    runtime_summary,
):
    """
    Print the summarized results.
    """

    print(
        "\nThroughput efficiency"
    )

    for num_jobs_value in JOB_COUNTS:

        num_jobs = int(
            num_jobs_value
        )

        print(
            f"\n{num_jobs} jobs "
            f"({WORKERS_PER_JOB * num_jobs} shared workers)"
        )

        for policy_name in [
            "BatchFlow",
            "Equal share",
        ]:

            result = (
                summary[
                    policy_name
                ][
                    num_jobs
                ]
            )

            print(
                f"  {policy_name:<12} "
                f"{result['mean']:.2f}% "
                f"+/- {result['ci95']:.2f}%"
            )

        runtime = (
            runtime_summary[
                num_jobs
            ]
        )

        print(
            "  Allocator    "
            f"{runtime['mean']:.3f} ms "
            f"+/- {runtime['ci95']:.3f} ms"
        )


# ==================================================================
# Main
# ==================================================================

def main():

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        efficiency_samples,
        batchflow_runtime_samples,
    ) = run_simulation()

    (
        summary,
        runtime_summary,
    ) = summarize_results(
        efficiency_samples=(
            efficiency_samples
        ),
        batchflow_runtime_samples=(
            batchflow_runtime_samples
        ),
    )

    figure_path = (
        OUTPUT_DIRECTORY
        / OUTPUT_FIGURE
    )

    csv_path = (
        OUTPUT_DIRECTORY
        / OUTPUT_CSV
    )

    create_scalability_plot(
        summary=summary,
        output_path=figure_path,
    )

    write_summary_csv(
        summary=summary,
        runtime_summary=runtime_summary,
        output_path=csv_path,
    )

    print_summary(
        summary=summary,
        runtime_summary=runtime_summary,
    )

    print(
        f"\nSaved figure: {figure_path}"
    )

    print(
        f"Saved results: {csv_path}"
    )


if __name__ == "__main__":
    main()
