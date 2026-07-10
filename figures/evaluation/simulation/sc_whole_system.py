"""
Whole-system scalability simulation for PyTorch, CoorDL,
TensorSocket, and BatchFlow.

The experiment varies the number of concurrent training jobs from
4 to 128. Each job runs on one dedicated GPU.

Jobs are organized into sharing groups. Jobs in the same group use
the same dataset and preprocessing pipeline but have different
accelerator execution times, representing differences in model
architecture, GPU type, or training configuration. Different groups
represent different datasets or preprocessing pipelines.

Every system receives the same total number of data workers:

    total workers =
        WORKERS_PER_JOB x number of jobs

Systems
-------
PyTorch
    Each job uses an independent data loader with a fixed number of
    workers. Data retrieval and preprocessing are repeated for every
    job.

CoorDL model
    Jobs in the same sharing group reuse prepared mini-batches but
    are modeled as progressing in lockstep. This is represented by
    zero consumer drift.

TensorSocket model
    Jobs in the same sharing group use one shared producer and may
    drift by at most TENSORSOCKET_BUFFER_BATCHES during a finite run.

BatchFlow
    Jobs in the same sharing group reuse prepared mini-batches and
    may progress independently. All workers form a global pool.
    BatchFlow repeatedly assigns the next worker to the sharing group
    with the largest expected increase in aggregate throughput.

Important
---------
This is a synthetic model of the mechanisms above, not a reproduction
of the complete systems. It assumes sufficient cache capacity for
BatchFlow to preserve asynchronous reuse and does not model storage
contention, communication overhead, GPU-to-GPU transfer costs, or
TensorSocket's optional MPS-based GPU balancing.

Outputs
-------
figures/scalability/
    fig_whole_system_scalability.pdf

figures/scalability/
    whole_system_scalability_results.csv
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import csv
import heapq

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


# ==================================================================
# Simulation configuration
# ==================================================================

RANDOM_SEED = 17

JOB_COUNTS = np.array(
    [
        4,
        8,
        16,
        32,
        64,
        128,
    ],
    dtype=int,
)

# One training job runs on each dedicated GPU.
GPUS_PER_JOB = 1

# Jobs in the same group use the same dataset and preprocessing
# pipeline, so their prepared mini-batches can be shared.
JOBS_PER_SHARING_GROUP = 4

# Each point is the mean across this many synthetic workloads.
NUM_REPETITIONS = 200

# Every system receives the same total worker capacity.
WORKERS_PER_JOB = 4

# Length of each simulated run.
BATCHES_PER_JOB = 1000

# CoorDL is modeled as synchronized consumption with no drift.
COORDL_BUFFER_BATCHES = 0

# TensorSocket is modeled with bounded consumer drift.
TENSORSOCKET_BUFFER_BATCHES = 500

# Give every active BatchFlow sharing group at least one worker,
# then allocate the remaining workers by marginal throughput gain.
MIN_WORKERS_PER_GROUP = 1

OUTPUT_DIRECTORY = Path(
    "outputs/whole_system_scalability"
)

OUTPUT_FIGURE = (
    "fig_whole_system_scalability.pdf"
)

OUTPUT_CSV = (
    "whole_system_scalability_results.csv"
)


# ==================================================================
# Shared-pipeline group model
# ==================================================================

@dataclass(frozen=True)
class SharingGroup:
    """
    A set of jobs that use one dataset and preprocessing pipeline.

    Parameters
    ----------
    compute_times_s
        Accelerator execution time per mini-batch for each job.

    one_worker_data_rate
        Mini-batches per second produced by one data worker.

    scaling_exponent
        Parallel-scaling exponent for data workers. Values below one
        model diminishing returns.
    """

    compute_times_s: np.ndarray
    one_worker_data_rate: float
    scaling_exponent: float

    @property
    def num_jobs(self) -> int:
        """Number of jobs in the sharing group."""

        return int(
            self.compute_times_s.size
        )

    @property
    def compute_limits(self) -> np.ndarray:
        """
        Compute-limited throughput of each job in mini-batches/s.
        """

        return (
            1.0
            / self.compute_times_s
        )

    def producer_throughput(
        self,
        num_workers: int,
    ) -> float:
        """
        Throughput of this data pipeline with num_workers workers.
        """

        num_workers = int(
            num_workers
        )

        if num_workers <= 0:
            return 0.0

        return float(
            self.one_worker_data_rate
            * (
                num_workers
                ** self.scaling_exponent
            )
        )

    def pytorch_throughput(
        self,
        workers_per_job: int,
    ) -> float:
        """
        Aggregate throughput with independent per-job data loaders.

        Every job repeats data preparation using its own fixed worker
        allocation.
        """

        local_pipeline_rate = (
            self.producer_throughput(
                num_workers=workers_per_job
            )
        )

        per_job_rates = np.minimum(
            self.compute_limits,
            local_pipeline_rate,
        )

        return float(
            np.sum(
                per_job_rates
            )
        )

    def coordinated_sharing_throughput(
        self,
        num_workers: int,
        batches_per_job: int,
        consumer_buffer_batches: int,
    ) -> float:
        """
        Aggregate throughput with shared preparation and bounded
        consumer drift.

        The shared producer prepares each mini-batch once. Each
        consumer has an unconstrained rate set by its accelerator and
        the producer. The slowest consumer defines the long-run pace.

        A faster consumer may finish earlier only if, at that time,
        the slowest consumer is within consumer_buffer_batches of
        completion. The returned metric is the sum of each job's
        average throughput over its own completion time.
        """

        batches_per_job = int(
            batches_per_job
        )

        consumer_buffer_batches = int(
            consumer_buffer_batches
        )

        if batches_per_job <= 0:
            raise ValueError(
                "BATCHES_PER_JOB must be positive."
            )

        if (
            consumer_buffer_batches < 0
            or consumer_buffer_batches >= batches_per_job
        ):
            raise ValueError(
                "consumer_buffer_batches must be in "
                "[0, batches_per_job)."
            )

        producer_rate = (
            self.producer_throughput(
                num_workers=num_workers
            )
        )

        unconstrained_rates = np.minimum(
            self.compute_limits,
            producer_rate,
        )

        slowest_rate = float(
            np.min(
                unconstrained_rates
            )
        )

        unconstrained_completion_times = (
            batches_per_job
            / unconstrained_rates
        )

        earliest_completion_under_drift = (
            (
                batches_per_job
                - consumer_buffer_batches
            )
            / slowest_rate
        )

        completion_times = np.maximum(
            unconstrained_completion_times,
            earliest_completion_under_drift,
        )

        per_job_average_rates = (
            batches_per_job
            / completion_times
        )

        return float(
            np.sum(
                per_job_average_rates
            )
        )

    def batchflow_throughput(
        self,
        num_workers: int,
    ) -> float:
        """
        Aggregate throughput with shared preparation and independent
        consumption.

        Prepared mini-batches are produced once and retained in cache,
        allowing jobs to consume them at different rates.
        """

        shared_producer_rate = (
            self.producer_throughput(
                num_workers=num_workers
            )
        )

        per_job_rates = np.minimum(
            self.compute_limits,
            shared_producer_rate,
        )

        return float(
            np.sum(
                per_job_rates
            )
        )


# ==================================================================
# Synthetic workload generation
# ==================================================================

def generate_sharing_group(
    rng: np.random.Generator,
) -> SharingGroup:
    """
    Generate one heterogeneous group of jobs sharing a pipeline.

    Current synthetic ranges:

        accelerator execution time:
            0.05--0.40 seconds per mini-batch

        worker-scaling exponent:
            0.72--0.95

        reference pipeline throughput:
            6--12 mini-batches/s

        workers needed to reach the reference throughput:
            2--16 workers
    """

    compute_times_s = np.exp(
        rng.uniform(
            low=np.log(0.05),
            high=np.log(0.40),
            size=JOBS_PER_SHARING_GROUP,
        )
    )

    scaling_exponent = float(
        rng.uniform(
            low=0.72,
            high=0.95,
        )
    )

    target_workers = float(
        rng.choice(
            np.array(
                [
                    2.0,
                    4.0,
                    6.0,
                    8.0,
                    12.0,
                    16.0,
                ],
                dtype=float,
            ),
            p=np.array(
                [
                    0.08,
                    0.18,
                    0.20,
                    0.22,
                    0.20,
                    0.12,
                ],
                dtype=float,
            ),
        )
    )

    reference_pipeline_rate = float(
        np.exp(
            rng.uniform(
                low=np.log(6.0),
                high=np.log(12.0),
            )
        )
    )

    one_worker_data_rate = (
        reference_pipeline_rate
        / (
            target_workers
            ** scaling_exponent
        )
    )

    # Add modest variation around the sampled pipeline profile.
    one_worker_data_rate *= float(
        rng.lognormal(
            mean=0.0,
            sigma=0.08,
        )
    )

    return SharingGroup(
        compute_times_s=np.asarray(
            compute_times_s,
            dtype=float,
        ),
        one_worker_data_rate=float(
            one_worker_data_rate
        ),
        scaling_exponent=float(
            scaling_exponent
        ),
    )


def generate_maximum_workload(
    rng: np.random.Generator,
) -> list[SharingGroup]:
    """
    Generate the maximum workload once.

    Smaller scales use prefixes of this workload so that points in
    one repetition are directly comparable.
    """

    maximum_num_jobs = int(
        JOB_COUNTS.max()
    )

    if (
        maximum_num_jobs
        % JOBS_PER_SHARING_GROUP
        != 0
    ):
        raise ValueError(
            "Every JOB_COUNTS entry must be divisible by "
            "JOBS_PER_SHARING_GROUP."
        )

    maximum_num_groups = (
        maximum_num_jobs
        // JOBS_PER_SHARING_GROUP
    )

    return [
        generate_sharing_group(
            rng=rng
        )
        for _ in range(
            maximum_num_groups
        )
    ]


# ==================================================================
# BatchFlow worker allocation
# ==================================================================

def marginal_batchflow_gain(
    group: SharingGroup,
    current_workers: int,
) -> float:
    """
    Throughput increase from assigning one more worker to a group.
    """

    current_workers = int(
        current_workers
    )

    return float(
        group.batchflow_throughput(
            num_workers=(
                current_workers
                + 1
            )
        )
        - group.batchflow_throughput(
            num_workers=current_workers
        )
    )


def allocate_batchflow_workers(
    groups: list[SharingGroup],
    total_workers: int,
) -> np.ndarray:
    """
    Allocate the global worker pool by marginal aggregate-throughput
    gain.

    Every group first receives MIN_WORKERS_PER_GROUP workers. Each
    remaining worker is assigned to the group with the largest
    current throughput gain.
    """

    num_groups = len(
        groups
    )

    total_workers = int(
        total_workers
    )

    minimum_required = (
        MIN_WORKERS_PER_GROUP
        * num_groups
    )

    if total_workers < minimum_required:
        raise ValueError(
            "The total worker pool is too small for the configured "
            "minimum allocation."
        )

    allocations = np.full(
        num_groups,
        MIN_WORKERS_PER_GROUP,
        dtype=np.int64,
    )

    remaining_workers = (
        total_workers
        - minimum_required
    )

    gain_heap: list[
        tuple[
            float,
            int,
        ]
    ] = []

    for group_index, group in enumerate(
        groups
    ):

        gain = marginal_batchflow_gain(
            group=group,
            current_workers=int(
                allocations[
                    group_index
                ]
            ),
        )

        # heapq is a minimum heap. Negate gains so the largest gain
        # is selected first.
        heapq.heappush(
            gain_heap,
            (
                -gain,
                int(
                    group_index
                ),
            ),
        )

    for _ in range(
        remaining_workers
    ):

        _, selected_group = heapq.heappop(
            gain_heap
        )

        selected_group = int(
            selected_group
        )

        allocations[
            selected_group
        ] += 1

        updated_gain = marginal_batchflow_gain(
            group=groups[
                selected_group
            ],
            current_workers=int(
                allocations[
                    selected_group
                ]
            ),
        )

        heapq.heappush(
            gain_heap,
            (
                -updated_gain,
                selected_group,
            ),
        )

    return allocations


# ==================================================================
# System-level throughput
# ==================================================================

def pytorch_aggregate_throughput(
    groups: list[SharingGroup],
) -> float:
    """
    Independent PyTorch data loaders with fixed per-job workers.
    """

    return float(
        sum(
            group.pytorch_throughput(
                workers_per_job=WORKERS_PER_JOB
            )
            for group in groups
        )
    )


def coordl_aggregate_throughput(
    groups: list[SharingGroup],
) -> float:
    """
    CoorDL-style shared preparation with zero modeled consumer drift.

    Each sharing group receives the same worker capacity that its
    independent PyTorch loaders would receive in total.
    """

    workers_per_group = (
        WORKERS_PER_JOB
        * JOBS_PER_SHARING_GROUP
    )

    return float(
        sum(
            group.coordinated_sharing_throughput(
                num_workers=workers_per_group,
                batches_per_job=BATCHES_PER_JOB,
                consumer_buffer_batches=(
                    COORDL_BUFFER_BATCHES
                ),
            )
            for group in groups
        )
    )


def tensorsocket_aggregate_throughput(
    groups: list[SharingGroup],
) -> float:
    """
    TensorSocket-style shared preparation with bounded consumer drift.

    Each sharing group receives the same worker capacity that its
    independent PyTorch loaders would receive in total.
    """

    workers_per_group = (
        WORKERS_PER_JOB
        * JOBS_PER_SHARING_GROUP
    )

    return float(
        sum(
            group.coordinated_sharing_throughput(
                num_workers=workers_per_group,
                batches_per_job=BATCHES_PER_JOB,
                consumer_buffer_batches=(
                    TENSORSOCKET_BUFFER_BATCHES
                ),
            )
            for group in groups
        )
    )


def batchflow_aggregate_throughput(
    groups: list[SharingGroup],
    total_workers: int,
) -> float:
    """
    BatchFlow with global worker allocation and asynchronous reuse.
    """

    allocations = allocate_batchflow_workers(
        groups=groups,
        total_workers=total_workers,
    )

    return float(
        sum(
            group.batchflow_throughput(
                num_workers=int(
                    num_workers
                )
            )
            for (
                group,
                num_workers,
            )
            in zip(
                groups,
                allocations,
            )
        )
    )


# ==================================================================
# Simulation
# ==================================================================

def run_simulation():
    """
    Run all systems over all concurrent-job counts.
    """

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    system_names = [
        "PyTorch",
        "CoorDL",
        "TensorSocket",
        "BatchFlow",
    ]

    throughput_samples = {
        system_name: {
            int(
                num_jobs
            ): []
            for num_jobs in JOB_COUNTS
        }
        for system_name in system_names
    }

    for _ in range(
        NUM_REPETITIONS
    ):

        maximum_workload = (
            generate_maximum_workload(
                rng=rng
            )
        )

        for num_jobs_value in JOB_COUNTS:

            num_jobs = int(
                num_jobs_value
            )

            if (
                num_jobs
                % JOBS_PER_SHARING_GROUP
                != 0
            ):
                raise ValueError(
                    "Every JOB_COUNTS entry must be divisible by "
                    "JOBS_PER_SHARING_GROUP."
                )

            num_groups = (
                num_jobs
                // JOBS_PER_SHARING_GROUP
            )

            groups = maximum_workload[
                :num_groups
            ]

            total_workers = (
                WORKERS_PER_JOB
                * num_jobs
            )

            throughput_samples[
                "PyTorch"
            ][
                num_jobs
            ].append(
                pytorch_aggregate_throughput(
                    groups=groups
                )
            )

            throughput_samples[
                "CoorDL"
            ][
                num_jobs
            ].append(
                coordl_aggregate_throughput(
                    groups=groups
                )
            )

            throughput_samples[
                "TensorSocket"
            ][
                num_jobs
            ].append(
                tensorsocket_aggregate_throughput(
                    groups=groups
                )
            )

            throughput_samples[
                "BatchFlow"
            ][
                num_jobs
            ].append(
                batchflow_aggregate_throughput(
                    groups=groups,
                    total_workers=total_workers,
                )
            )

    return throughput_samples


# ==================================================================
# Result summarization and export
# ==================================================================

def summarize_results(
    throughput_samples,
):
    """
    Compute mean aggregate throughput for every point.
    """

    summary = {}

    for (
        system_name,
        results_by_job_count,
    ) in throughput_samples.items():

        summary[
            system_name
        ] = {}

        for (
            num_jobs,
            values,
        ) in results_by_job_count.items():

            values_array = np.asarray(
                values,
                dtype=float,
            )

            if values_array.size == 0:
                raise ValueError(
                    "At least one repetition is required."
                )

            summary[
                system_name
            ][
                num_jobs
            ] = float(
                np.mean(
                    values_array
                )
            )

    return summary


def write_summary_csv(
    summary,
    output_path: Path,
):
    """
    Write mean aggregate throughput to CSV.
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
                "num_gpus",
                "num_sharing_groups",
                "total_workers",
                "system",
                "mean_aggregate_throughput_batches_per_s",
            ]
        )

        for num_jobs_value in JOB_COUNTS:

            num_jobs = int(
                num_jobs_value
            )

            num_gpus = (
                GPUS_PER_JOB
                * num_jobs
            )

            num_groups = (
                num_jobs
                // JOBS_PER_SHARING_GROUP
            )

            total_workers = (
                WORKERS_PER_JOB
                * num_jobs
            )

            for system_name in [
                "PyTorch",
                "CoorDL",
                "TensorSocket",
                "BatchFlow",
            ]:

                writer.writerow(
                    [
                        num_jobs,
                        num_gpus,
                        num_groups,
                        total_workers,
                        system_name,
                        summary[
                            system_name
                        ][
                            num_jobs
                        ],
                    ]
                )


# ==================================================================
# Plot style
# ==================================================================

def throughput_formatter(
    value,
    position,
):
    """
    Format aggregate-throughput ticks.
    """

    del position

    if abs(
        value
        - round(
            value
        )
    ) < 1e-6:

        return (
            f"{value:,.0f}"
        )

    return (
        f"{value:,.1f}"
    )


def configure_plot_style():
    """
    Match the style of the HPO throughput figure.
    """

    plt.rcParams.update({
        "font.size": 8,
        "font.family": "serif",
        "font.serif": [
            "Linux Libertine",
            "Libertine",
            "Times",
            "DejaVu Serif",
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
# Plot generation
# ==================================================================

def create_scalability_plot(
    summary,
    output_path: Path,
):
    """
    Create the aggregate-throughput scaling plot.
    """

    configure_plot_style()

    figure, axis = plt.subplots(
        figsize=(
            3.4,
            2.4,
        )
    )

    visual_map = {
        "PyTorch": {
            "color": "#CCCCCC",
            "marker": "^",
            "linestyle": ":",
        },
        "CoorDL": {
            "color": "#A3B6CE",
            "marker": "D",
            "linestyle": "-.",
        },
        "TensorSocket": {
            "color": "#EB9B07",
            "marker": "s",
            "linestyle": "--",
        },
        "BatchFlow": {
            "color": "#127A7A",
            "marker": "o",
            "linestyle": "-",
        },
    }

    for system_name in [
        "PyTorch",
        "CoorDL",
        "TensorSocket",
        "BatchFlow",
    ]:

        y_values = np.array(
            [
                summary[
                    system_name
                ][
                    int(
                        num_jobs
                    )
                ]
                for num_jobs in JOB_COUNTS
            ],
            dtype=float,
        )

        style = visual_map[
            system_name
        ]

        axis.plot(
            JOB_COUNTS,
            y_values,
            marker=style[
                "marker"
            ],
            markersize=4.5,
            linewidth=2.0,
            linestyle=style[
                "linestyle"
            ],
            color=style[
                "color"
            ],
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=system_name,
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
            str(
                int(
                    num_jobs
                )
            )
            for num_jobs in JOB_COUNTS
        ]
    )

    axis.minorticks_off()

    axis.set_xlabel(
        "Concurrent jobs (1 GPU/job)"
    )

    axis.set_ylabel(
        "Aggregate throughput\n(batches/s)",
        labelpad=2,
    )

    axis.set_xlim(
        JOB_COUNTS.min(),
        JOB_COUNTS.max(),
    )

    axis.set_ylim(
        bottom=0,
    )

    axis.yaxis.set_major_formatter(
        FuncFormatter(
            throughput_formatter
        )
    )

    axis.grid(
        axis="y",
        linestyle="--",
        linewidth=0.4,
        alpha=0.7,
        zorder=0,
    )

    axis.set_axisbelow(
        True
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
        loc="upper left",
        frameon=True,
        ncol=2,
        borderpad=0.3,
        handletextpad=0.4,
        columnspacing=0.8,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        bbox_inches="tight",
        pad_inches=0.01,
    )

    plt.close(
        figure
    )


# ==================================================================
# Console output
# ==================================================================

def print_summary(
    summary,
):
    """
    Print mean aggregate throughput.
    """

    print(
        "\nAggregate throughput "
        "(batches/s)"
    )

    for num_jobs_value in JOB_COUNTS:

        num_jobs = int(
            num_jobs_value
        )

        print(
            f"\n{num_jobs} concurrent jobs "
            f"({num_jobs} GPUs, "
            f"{WORKERS_PER_JOB * num_jobs} workers, "
            f"{num_jobs // JOBS_PER_SHARING_GROUP} sharing groups)"
        )

        for system_name in [
            "PyTorch",
            "CoorDL",
            "TensorSocket",
            "BatchFlow",
        ]:

            print(
                f"  {system_name:<12} "
                f"{summary[system_name][num_jobs]:.2f}"
            )


# ==================================================================
# Main
# ==================================================================

def main():

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    throughput_samples = (
        run_simulation()
    )

    summary = summarize_results(
        throughput_samples=(
            throughput_samples
        )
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
        output_path=csv_path,
    )

    print_summary(
        summary=summary
    )

    print(
        f"\nSaved figure: "
        f"{figure_path}"
    )

    print(
        f"Saved results: "
        f"{csv_path}"
    )


if __name__ == "__main__":
    main()
