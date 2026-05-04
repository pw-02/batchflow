# BatchFlow

BatchFlow is a distributed data-loading and batch orchestration system for machine learning training pipelines.

It decouples data preparation from training so batches can be planned, materialized, reused, and delivered to training jobs on demand.

---

## 🏗️ Deployment Modes

### Colocated / Single-Node

Coordinator, workers, and training jobs run on the same machine.

This is the main mode used by the quick start examples below. The synthetic examples run entirely in memory and do not require S3 or any external dataset. The PyTorch S3 example requires access to an S3 bucket containing a dataset.

See `datasets/prepare_datasets.md` for instructions on preparing and uploading datasets (ImageNet, Open Images, COCO) to S3.

### Disaggregated / Multi-Node

Coordinator, workers, and training jobs can run on different machines.

This is intended for larger deployments where workers can be scaled independently from the training jobs.

---

## Quick Start

The examples below run BatchFlow and assioated jobs end-to-end on a single machine.

### 1. Run Synthetic Jobs

    python -m batchflow.dev.run_local_multi_synthetic_jobs

This starts a local coordinator and one or more workers, registers an in-memory synthetic dataset, and runs lightweight synthetic jobs against it.

To run a single job:

    python -m batchflow.dev.run_local_multi_synthetic_jobs \
      --num-jobs 1

To run multiple jobs with more workers:

    python -m batchflow.dev.run_local_multi_synthetic_jobs \
      --num-jobs 4 \
      --num-workers 2

---

### 2. Run PyTorch Training Jobs with an S3 Dataset

    python -m batchflow.dev.run_pytorch_training_job_s3 \
      --prefix-uri s3://your-bucket/path \
      --dataset-id your-dataset

This starts a local coordinator and one or more workers, registers an S3 image-folder dataset, and runs one or more PyTorch training jobs using the BatchFlow `IterableDataset` integration.

To run multiple training jobs with more workers:

    python -m batchflow.dev.run_pytorch_training_job_s3 \
      --prefix-uri s3://cifar10-bf \
      --dataset-id cifar10 \
      --num-jobs 2 \
      --num-workers 2

---

<!-- ### 3. Start Only the BatchFlow Services

    python -m batchflow.deployment.launch_batchflow

This starts the coordinator and workers from the default config:

    batchflow/config/config.yaml

Use this when you want to keep BatchFlow running separately and connect clients or training jobs to it.

--- -->

### 3. Outputs

Quick start scripts write results under `results/`.

Synthetic jobs:

    results/synthetic_runs/local_synthetic_jobs_<run_id>/
    ├── metrics.csv
    ├── summary.csv
    └── runtime/

PyTorch S3 training:

    results/pytorch_s3_runs/pytorch_s3_training_<run_id>/
    ├── metrics_training-job-0.csv
    └── runtime/

---
## 🧪 Running BatchFlow as a Service

The quick start commands are self-contained: they start the coordinator, start workers, run a small workload, and then shut everything down.

For longer-running experiments, start BatchFlow as a service first. Then, run experiments separately and configure them to use that service.
### 1. Start BatchFlow

    python -m batchflow.deployment.launch_batchflow

By default, this uses:

    batchflow/config/config.yaml

### 2. Run an Experiment

Experiments are configured with Hydra. Each run selects a system and a workload:

    experiments/config/system/
    ├── batchflow.yaml
    └── pytorch.yaml

    experiments/config/workload/
    ├── imagenet_1j_resnet18.yaml
    └── imagenet_4j_mixed.yaml

RRun a BatchFlow experiment:

    python -m experiments.run_experiment \
      system=batchflow \
      workload=imagenet_4j_mixed

Run the PyTorch baseline:

    python -m experiments.run_experiment \
      system=pytorch \
      workload=imagenet_4j_mixed

### 3. Outputs

Experiment results are written under:

    exp_results/<workload_name>/<run_id>/

Each run includes metrics, summaries, and the resolved configuration.