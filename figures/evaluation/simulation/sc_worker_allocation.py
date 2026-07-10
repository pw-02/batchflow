"""
Simulated multi-job scaling for BatchFlow and a bounded-drift
TensorSocket-style shared data loader.

The simulation measures aggregate training throughput as the sum of
per-job mini-batch throughputs across concurrent jobs.

Scale:

    one training job per GPU

    number of jobs =
        number of GPUs

    total data workers =
        workers per job x number of jobs

Workload model:

    All jobs in one repetition train over the same dataset and use
    the same preprocessing pipeline. Their accelerator execution
    times differ to model different architectures or training
    configurations.

Shared producer:

    producer throughput =
        one-worker data rate
        x workers**parallel-scaling-exponent

BatchFlow model:

    Prepared mini-batches may be reused asynchronously from cache.
    Jobs may therefore progress independently.

    unconstrained throughput of job i =
        min(
            compute-limited throughput of job i,
            shared producer throughput,
        )

TensorSocket-style bounded-drift model:

    TensorSocket consumers share one producer and may drift by at
    most CONSUMER_BUFFER_BATCHES. A faster job can therefore finish
    a finite run slightly ahead of the slowest job, but cannot
    sustain an arbitrarily larger long-run progress rate.

    For a run of B batches per job, let r_min be the smallest
    unconstrained consumer rate. A job cannot finish before either:

        B / its own unconstrained rate

    or the time at which the slowest consumer has completed
    B - CONSUMER_BUFFER_BATCHES batches:

        (B - CONSUMER_BUFFER_BATCHES) / r_min

    This approximation reduces to the previous synchronized-rate
    model when CONSUMER_BUFFER_BATCHES is zero.

Important:

    This is a synthetic model, not a reproduction of the complete
    TensorSocket implementation. It does not model MPS-based GPU
    sharing, communication overhead, GPU-to-GPU transfer costs,
    producer/consumer jitter, or epoch-boundary synchronization.

Outputs:

    figures/scalability/
        fig_gpu_scalability_batchflow_tensorsocket_bounded_drift.pdf

    figures/scalability/
        gpu_scalability_batchflow_tensorsocket_bounded_drift.csv
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


# ==================================================================
# Simulation configuration
# ==================================================================

RANDOM_SEED = 17

JOB_COUNTS = np.array(
    [
        1,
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

# One training job runs on each dedicated GPU.
GPUS_PER_JOB = 1

# For each job count, generate this many independent heterogeneous
# sets of concurrent jobs.
NUM_REPETITIONS = 200

# The shared data-worker pool grows proportionally with job count.
WORKERS_PER_JOB = 4

# Number of mini-batches processed by each job in the finite run used
# to convert bounded drift into an average per-job throughput.
BATCHES_PER_JOB = 1000

# TensorSocket's consumer-side buffer. The paper reports that a
# buffer of two batches is sufficient for similar training tasks.
CONSUMER_BUFFER_BATCHES = 50

OUTPUT_DIRECTORY = Path(
    "figures/scalability"
)

OUTPUT_FIGURE = (
    "fig_gpu_scalability_batchflow_tensorsocket_bounded_drift.pdf"
)

OUTPUT_CSV = (
    "gpu_scalability_batchflow_tensorsocket_bounded_drift.csv"
)


# ==================================================================
# Workload model
# ==================================================================

@dataclass(frozen=True)
class SharedPipelineWorkload:
    """
    One set of concurrent jobs sharing a dataset and input pipeline.

    Parameters
    ----------
    compute_times_s
        Accelerator-side execution time per mini-batch for each job.

    one_worker_data_rate
        Mini-batches per second produced by one data worker.

    scaling_exponent
        Parallel-scaling exponent for the shared data workers.
        Values below one model diminishing returns.
    """

    compute_times_s: np.ndarray

    one_worker_data_rate: float

    scaling_exponent: float

    @property
    def num_jobs(self) -> int:
        """Number of concurrent training jobs."""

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
        Throughput of the shared input pipeline in mini-batches/s.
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


# ==================================================================
# Synthetic workload generation
# ==================================================================

def generate_workload(
    num_jobs: int,
    rng: np.random.Generator,
) -> SharedPipelineWorkload:
    """
    Generate one heterogeneous set of jobs sharing one input
    pipeline.

    Replace these distributions with measured profiles before
    treating the numerical values as representative of a deployment.

    Current synthetic ranges:

        accelerator execution time:
            0.05--0.40 seconds per mini-batch

        worker-scaling exponent:
            0.72--0.95

        reference producer throughput:
            6--12 mini-batches/s

        workers needed to reach the reference producer throughput:
            2--16 workers
    """

    num_jobs = int(
        num_jobs
    )

    compute_times_s = np.exp(
        rng.uniform(
            low=np.log(0.05),
            high=np.log(0.40),
            size=num_jobs,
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
                ]
            ),
            p=np.array(
                [
                    0.08,
                    0.18,
                    0.20,
                    0.22,
                    0.20,
                    0.12,
                ]
            ),
        )
    )

    reference_producer_rate = float(
        np.exp(
            rng.uniform(
                low=np.log(6.0),
                high=np.log(12.0),
            )
        )
    )

    one_worker_data_rate = (
        reference_producer_rate
        / (
            target_workers
            ** scaling_exponent
        )
    )

    one_worker_data_rate *= float(
        rng.lognormal(
            mean=0.0,
            sigma=0.08,
        )
    )

    return SharedPipelineWorkload(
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


# ==================================================================
# Throughput models
# ==================================================================

def unconstrained_consumer_rates(
    workload: SharedPipelineWorkload,
    total_workers: int,
) -> np.ndarray:
    """
    Return the per-job rates before any cross-consumer
    synchronization constraint is applied.
    """

    producer_rate = (
        workload.producer_throughput(
            num_workers=total_workers
        )
    )

    return np.minimum(
        workload.compute_limits,
        producer_rate,
    )


def batchflow_aggregate_throughput(
    workload: SharedPipelineWorkload,
    total_workers: int,
) -> float:
    """
    Model BatchFlow with asynchronous reuse.

    Cached outputs allow jobs to consume the shared stream
    independently, so aggregate throughput is the sum of their
    unconstrained rates.
    """

    rates = unconstrained_consumer_rates(
        workload=workload,
        total_workers=total_workers,
    )

    return float(
        np.sum(
            rates
        )
    )


def tensorsocket_aggregate_throughput(
    workload: SharedPipelineWorkload,
    total_workers: int,
    batches_per_job: int,
    consumer_buffer_batches: int,
) -> float:
    """
    Model TensorSocket-style bounded consumer drift.

    Each consumer has its own unconstrained compute/producer rate,
    but may lead the slowest consumer by at most the configured
    number of batches. The returned metric is the sum of the average
    throughput achieved by each job over a finite run.

    With a zero-sized buffer, every job is limited to the slowest
    consumer's rate, reproducing the previous synchronized model.
    """

    batches_per_job = int(
        batches_per_job
    )

    consumer_buffer_batches = int(
        consumer_buffer_batches
    )

    if batches_per_job <= 0:
        raise ValueError(
            "batches_per_job must be positive."
        )

    if consumer_buffer_batches < 0:
        raise ValueError(
            "consumer_buffer_batches cannot be negative."
        )

    if consumer_buffer_batches >= batches_per_job:
        raise ValueError(
            "consumer_buffer_batches must be smaller than "
            "batches_per_job."
        )

    rates = unconstrained_consumer_rates(
        workload=workload,
        total_workers=total_workers,
    )

    slowest_rate = float(
        np.min(
            rates
        )
    )

    # A faster job may finish when the slowest consumer is no more
    # than consumer_buffer_batches behind it.
    earliest_finish_allowed_by_drift = (
        (
            batches_per_job
            - consumer_buffer_batches
        )
        / slowest_rate
    )

    unconstrained_completion_times = (
        batches_per_job
        / rates
    )

    completion_times = np.maximum(
        unconstrained_completion_times,
        earliest_finish_allowed_by_drift,
    )

    per_job_average_throughput = (
        batches_per_job
        / completion_times
    )

    return float(
        np.sum(
            per_job_average_throughput
        )
    )


# ==================================================================
# Statistics
# ==================================================================

def arithmetic_mean(
    values: list[float],
) -> float:
    """Return the arithmetic mean."""

    values_array = np.asarray(
        values,
        dtype=float,
    )

    if values_array.size == 0:
        raise ValueError(
            "At least one repetition is required."
        )

    return float(
        np.mean(
            values_array
        )
    )


# ==================================================================
# Simulation
# ==================================================================

def run_simulation():
    """
    Run both throughput models for all concurrent-job counts.
    """

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    throughput_samples = {
        "BatchFlow": {
            int(
                num_jobs
            ): []
            for num_jobs in JOB_COUNTS
        },
        "TensorSocket": {
            int(
                num_jobs
            ): []
            for num_jobs in JOB_COUNTS
        },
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

            workload = generate_workload(
                num_jobs=num_jobs,
                rng=rng,
            )

            throughput_samples[
                "BatchFlow"
            ][
                num_jobs
            ].append(
                batchflow_aggregate_throughput(
                    workload=workload,
                    total_workers=total_workers,
                )
            )

            throughput_samples[
                "TensorSocket"
            ][
                num_jobs
            ].append(
                tensorsocket_aggregate_throughput(
                    workload=workload,
                    total_workers=total_workers,
                    batches_per_job=BATCHES_PER_JOB,
                    consumer_buffer_batches=(
                        CONSUMER_BUFFER_BATCHES
                    ),
                )
            )

    return throughput_samples


# ==================================================================
# Result summarization
# ==================================================================

def summarize_results(
    throughput_samples,
):
    """Compute mean aggregate throughput."""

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

            summary[
                system_name
            ][
                num_jobs
            ] = {
                "mean": arithmetic_mean(
                    values
                )
            }

    return summary


# ==================================================================
# CSV export
# ==================================================================

def write_summary_csv(
    summary,
    output_path: Path,
):
    """Write summarized simulation results to CSV."""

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
                "total_workers",
                "batches_per_job",
                "consumer_buffer_batches",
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

            total_workers = (
                WORKERS_PER_JOB
                * num_jobs
            )

            for system_name in [
                "BatchFlow",
                "TensorSocket",
            ]:

                result = (
                    summary[
                        system_name
                    ][
                        num_jobs
                    ]
                )

                writer.writerow(
                    [
                        num_jobs,
                        num_gpus,
                        total_workers,
                        BATCHES_PER_JOB,
                        CONSUMER_BUFFER_BATCHES,
                        system_name,
                        result[
                            "mean"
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
    """Format aggregate-throughput ticks."""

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
    """Match the visual style used by the evaluation figures."""

    # --- Matplotlib style ---
    plt.rcParams.update({
        "font.size": 8,
        "font.family": "serif",
        "font.serif": ["Linux Libertine", "Libertine", "Times"],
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
    """Create the aggregate-throughput scaling plot."""

    configure_plot_style()

    figure, axis = plt.subplots(
        figsize=(
            3.4,
            2.4,
        )
    )

    batchflow_throughput = np.array(
        [
            summary[
                "BatchFlow"
            ][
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

    tensorsocket_throughput = np.array(
        [
            summary[
                "TensorSocket"
            ][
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

    axis.plot(
        JOB_COUNTS,
        batchflow_throughput,
        marker="o",
        markersize=4.5,
        linewidth=2.2,
        color="#8c1515",
        label="BatchFlow",
        zorder=3,
    )

    axis.plot(
        JOB_COUNTS,
        tensorsocket_throughput,
        marker="s",
        markersize=4.5,
        linewidth=2.2,
        linestyle="--",
        color="#006d77",
        label="TensorSocket",
        zorder=3,
    )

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
        "Throughput\n(batches/s)"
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

    axis.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7, zorder=0)

    # axis.grid(
    #     axis="both",
    #     linestyle=":",
    #     linewidth=0.6,
    #     alpha=0.6,
    # )

    axis.set_axisbelow(
        True
    )

    axis.tick_params(
        direction="out",
        length=3,
        width=0.8,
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
        borderpad=0.3,
        handletextpad=0.4,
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
):
    """Print aggregate throughput for each job count."""

    print(
        "\nAggregate throughput "
        "(mini-batches/s)"
    )

    print(
        f"TensorSocket buffer: "
        f"{CONSUMER_BUFFER_BATCHES} batches"
    )

    print(
        f"Finite run: "
        f"{BATCHES_PER_JOB} batches/job"
    )

    for num_jobs_value in JOB_COUNTS:

        num_jobs = int(
            num_jobs_value
        )

        num_gpus = (
            GPUS_PER_JOB
            * num_jobs
        )

        total_workers = (
            WORKERS_PER_JOB
            * num_jobs
        )

        print(
            f"\n{num_jobs} job"
            f"{'' if num_jobs == 1 else 's'} "
            f"({num_gpus} GPU"
            f"{'' if num_gpus == 1 else 's'}, "
            f"{total_workers} shared workers)"
        )

        for system_name in [
            "BatchFlow",
            "TensorSocket",
        ]:

            result = (
                summary[
                    system_name
                ][
                    num_jobs
                ]
            )

            print(
                f"  {system_name:<12} "
                f"{result['mean']:.2f} "
                "mini-batches/s"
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
