"""
Simulated scalability for PyTorch, CoorDL, TensorSocket, and BatchFlow
with one shared dataset and preprocessing pipeline.

The experiment varies the number of concurrent training jobs from
4 to 128. Each job runs on one dedicated GPU.

All jobs in a workload:
    - access the same dataset,
    - use the same preprocessing pipeline, and
    - process the same sequence of mini-batches.

Jobs differ only in accelerator execution time, representing
differences in model architecture, GPU type, or training
configuration.

Every system receives the same total worker capacity:

    total workers =
        WORKERS_PER_JOB x number of jobs

Systems
-------
PyTorch
    Each job uses an independent data loader with a fixed number of
    workers. Data retrieval and preprocessing are repeated for every
    job, so prepared mini-batches are not reused across jobs.

CoorDL model
    All jobs share one producer and reuse prepared mini-batches.
    Jobs are modeled as synchronized, with zero consumer drift.

TensorSocket model
    All jobs share one producer and reuse prepared mini-batches.
    A job may progress up to TENSORSOCKET_BUFFER_BATCHES ahead of the
    slowest job during a finite run.

BatchFlow
    All jobs share prepared mini-batches but may consume them
    independently. The shared worker pool supplies the common
    preprocessing pipeline.

Important
---------
This is a synthetic model of the mechanisms above, not a reproduction
of the complete systems. It assumes sufficient cache capacity for
BatchFlow to preserve asynchronous reuse and does not model storage
contention, communication overhead, GPU-to-GPU transfer costs, or
TensorSocket's optional MPS-based GPU balancing.

Because every job uses the same preprocessing pipeline, this version
evaluates shared-data scaling and asynchronous consumption. It does
not model worker reallocation across multiple distinct pipelines.

Output
------
single_pipeline_scalability_results.csv
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import csv

import numpy as np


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

# Each point is the mean across this many synthetic workloads.
NUM_REPETITIONS = 200

# Every system receives the same total worker capacity.
WORKERS_PER_JOB = 4

# Length of each simulated run.
BATCHES_PER_JOB = 1000

# CoorDL is modeled as synchronized consumption.
COORDL_BUFFER_BATCHES = 0

# TensorSocket is modeled with bounded consumer drift.
TENSORSOCKET_BUFFER_BATCHES = 680

OUTPUT_CSV = Path(
    "single_pipeline_scalability_results.csv"
)


# ==================================================================
# Workload model
# ==================================================================

@dataclass(frozen=True)
class SharedWorkload:
    """
    Concurrent jobs that use one dataset and preprocessing pipeline.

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
        """Number of concurrent jobs."""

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
        Throughput of the preprocessing pipeline with num_workers.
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
        Aggregate throughput with independent PyTorch data loaders.

        Every job receives the same fixed number of workers and
        repeats data preparation independently.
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
        total_workers: int,
        batches_per_job: int,
        consumer_buffer_batches: int,
    ) -> float:
        """
        Aggregate throughput with shared preparation and bounded
        consumer drift.

        The shared producer prepares each mini-batch once.

        Each job's unconstrained rate is limited by its accelerator
        execution rate and the shared producer rate. The slowest job
        defines the long-run pace. Faster jobs may finish earlier only
        if the slowest job is within consumer_buffer_batches of
        completion.

        Setting consumer_buffer_batches to zero models synchronized
        consumption.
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

        shared_producer_rate = (
            self.producer_throughput(
                num_workers=total_workers
            )
        )

        unconstrained_rates = np.minimum(
            self.compute_limits,
            shared_producer_rate,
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
        total_workers: int,
    ) -> float:
        """
        Aggregate throughput with shared preparation and independent
        consumption.

        Prepared mini-batches are produced once and retained for
        reuse, allowing each job to progress at its own rate.
        """

        shared_producer_rate = (
            self.producer_throughput(
                num_workers=total_workers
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

def generate_maximum_workload(
    rng: np.random.Generator,
) -> SharedWorkload:
    """
    Generate one maximum-size workload.

    Smaller job counts use prefixes of the same accelerator-time
    sample so that points within a repetition are directly
    comparable.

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

    max_num_jobs = int(
        JOB_COUNTS.max()
    )

    compute_times_s = np.exp(
        rng.uniform(
            low=np.log(0.05),
            high=np.log(0.40),
            size=max_num_jobs,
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

    return SharedWorkload(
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


def prefix_workload(
    maximum_workload: SharedWorkload,
    num_jobs: int,
) -> SharedWorkload:
    """
    Return the first num_jobs jobs from a maximum-size workload.
    """

    num_jobs = int(
        num_jobs
    )

    return SharedWorkload(
        compute_times_s=(
            maximum_workload.compute_times_s[
                :num_jobs
            ]
        ),
        one_worker_data_rate=(
            maximum_workload.one_worker_data_rate
        ),
        scaling_exponent=(
            maximum_workload.scaling_exponent
        ),
    )


# ==================================================================
# Simulation
# ==================================================================

def run_simulation():
    """
    Run all four systems over all concurrent-job counts.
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

            workload = prefix_workload(
                maximum_workload=(
                    maximum_workload
                ),
                num_jobs=num_jobs,
            )

            total_workers = (
                WORKERS_PER_JOB
                * num_jobs
            )

            throughput_samples[
                "PyTorch"
            ][
                num_jobs
            ].append(
                workload.pytorch_throughput(
                    workers_per_job=(
                        WORKERS_PER_JOB
                    )
                )
            )

            throughput_samples[
                "CoorDL"
            ][
                num_jobs
            ].append(
                workload.coordinated_sharing_throughput(
                    total_workers=(
                        total_workers
                    ),
                    batches_per_job=(
                        BATCHES_PER_JOB
                    ),
                    consumer_buffer_batches=(
                        COORDL_BUFFER_BATCHES
                    ),
                )
            )

            throughput_samples[
                "TensorSocket"
            ][
                num_jobs
            ].append(
                workload.coordinated_sharing_throughput(
                    total_workers=(
                        total_workers
                    ),
                    batches_per_job=(
                        BATCHES_PER_JOB
                    ),
                    consumer_buffer_batches=(
                        TENSORSOCKET_BUFFER_BATCHES
                    ),
                )
            )

            throughput_samples[
                "BatchFlow"
            ][
                num_jobs
            ].append(
                workload.batchflow_throughput(
                    total_workers=(
                        total_workers
                    )
                )
            )

    return throughput_samples


# ==================================================================
# Summarization and CSV output
# ==================================================================

def summarize_results(
    throughput_samples,
):
    """
    Compute mean aggregate throughput for every system and job count.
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
            f"{WORKERS_PER_JOB * num_jobs} workers)"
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

    throughput_samples = (
        run_simulation()
    )

    summary = summarize_results(
        throughput_samples=(
            throughput_samples
        )
    )

    write_summary_csv(
        summary=summary,
        output_path=OUTPUT_CSV,
    )

    print_summary(
        summary=summary
    )

    print(
        f"\nSaved results: "
        f"{OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()
