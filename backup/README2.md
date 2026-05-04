# BatchFlow

BatchFlow is a distributed data-loading and batch orchestration system for machine learning training pipelines.

It decouples data preparation from training, enabling scalable, on-demand batch generation, reuse of data across jobs, and efficient delivery of batches to training processes.

---

## 🏗️ Deployment Modes

BatchFlow supports different deployment configurations depending on your setup.

### Colocated / Single-Node

- Coordinator, workers, and training jobs run on the same machine.
- Used by the quick start examples and local development scripts.
- This is the simplest way to validate BatchFlow end-to-end.

### Disaggregated / Multi-Node

- Coordinator, workers, and training jobs can run on different machines.
- Workers can be scaled independently.
- Training jobs connect to a remote coordinator.

> The examples below use the colocated setup for simplicity.

---

## 🚀 Quick Start

The examples below run BatchFlow end-to-end on a single machine, including:

- a coordinator
- one or more workers
- one or more client/training jobs

---

### 1. Run a Single Synthetic JSON Job

    python -m batchflow.dev.run_local_single_synthetic_job

**What this does:**

- Uses a synthetic in-memory dataset: `memory://synthetic`
- Starts:
  - 1 coordinator
  - 1 worker by default
  - 1 synthetic JSON client job
- Writes metrics and logs to `results/synthetic_runs/`.

Example with overrides:

    python -m batchflow.dev.run_local_single_synthetic_job \
      --num-workers 2 \
      --num-dataset-samples 100 \
      --batch-size 10 \
      --max-batches 50

---

### 2. Run Multiple Synthetic JSON Jobs

    python -m batchflow.dev.run_local_multi_synthetic_jobs

**What this does:**

- Uses the same synthetic in-memory dataset.
- Runs multiple client jobs concurrently.
- Helps test scheduler behavior, pending/ready batch handles, and reuse under contention.
- Writes `metrics.csv` and `summary.csv` to `results/synthetic_runs/`.

Example:

    python -m batchflow.dev.run_local_multi_synthetic_jobs \
      --num-clients 4 \
      --num-workers 2 \
      --num-dataset-samples 100 \
      --batch-size 10 \
      --max-batches 50

---

### 3. Run a PyTorch Training Job with an S3 Dataset

    python -m batchflow.dev.run_pytorch_training_job_s3 \
      --prefix-uri s3://your-bucket/path \
      --dataset-id your-dataset \

**What this does:**

- Builds/registers an S3 image-folder dataset.
- Starts a local coordinator and workers.
- Runs one or more PyTorch training jobs.
- Uses the BatchFlow PyTorch `IterableDataset` integration.
- Workers fetch, decode, transform, and serve `torch_batch` payloads.

Example:

    python -m batchflow.dev.run_pytorch_training_job_s3 \
      --prefix-uri s3://cifar10-bf \
      --dataset-id cifar10 \
      --transform-name cifar10_train \
      --batch-size 64 \
      --num-classes 10 \
      --num-jobs 2 \
      --num-workers 2 \
      --max-steps 50

---

### 4. Start Only the BatchFlow Services

You can also launch just the coordinator and workers:

    python -m batchflow.deployment.launch_batchflow

This uses the Hydra config in:

    batchflow/config/config.yaml

This is useful when you want to run clients or training jobs separately against a running BatchFlow deployment.

---

**Synthetic JSON client**

`synthetic_json_client.py` is a lightweight development client. It does not require PyTorch and is used to test BatchFlow scheduling, materialization, fetching, and metrics.

**PyTorch S3 training job**

`run_pytorch_training_job_s3.py` uses the real PyTorch integration:

    batchflow/integrations/pytorch/

---

## ⚙️ Configuration

BatchFlow’s direct deployment launcher uses Hydra config files:

    batchflow/config/
    ├── config.yaml
    ├── dataset/
    │   ├── cifar10.yaml
    │   └── imagenet.yaml
    └── deployment/
        └── colocated.yaml
---

## 📊 Outputs

Quick start scripts write results under `results/`.

Single synthetic job:

    results/synthetic_runs/local_synthetic_job_<run_id>/
    ├── metrics.csv
    └── runtime/
        ├── batchflow.log
        └── worker-local-worker-0.log

Multiple synthetic jobs:

    results/synthetic_runs/local_multi_synthetic_jobs_<run_id>/
    ├── metrics.csv
    ├── summary.csv
    └── runtime/
        ├── batchflow.log
        └── worker-local-worker-0.log

PyTorch S3 training:

    results/pytorch_s3_runs/pytorch_s3_training_<run_id>/
    ├── metrics_training-job-0.csv
    └── runtime/
        ├── batchflow.log
        └── worker-local-worker-0.log

---


## 🧪 Running Experiments

For real workloads, use the experiment runner.

---

## 📦 Experiment Structure

Each experiment is defined by two components:

- **System** — which backend to use  
  - `batchflow` (distributed pipeline)  
  - `pytorch` (baseline DataLoader)  

- **Workload** — what to run  
  - dataset, model, and training configuration  
  - data-loading behavior (e.g., workers, prefetching)  

---

## ▶️ Running a Multi-Job Experiment

### 1. Start BatchFlow

BatchFlow must be running before launching experiments.

    python -m batchflow.deployment.launch_batchflow

By default, this uses the configuration in `batchflow/config/config.yaml`.

---

### 2. Configure BatchFlow (optional)

BatchFlow is configured via `batchflow/config/config.yaml`.

---

#### Minimal Example

    deployment:
      mode: local

      coordinator:
        host: 127.0.0.1
        port: 50051

      worker_nodes:
        - name: local
          host: 127.0.0.1
          worker_count: 2
          worker_port_start: 6000
          cache_dir: ./tmp/batchflow_cache

---

#### Key Components

**Coordinator**
- `host`, `port` — the central service that trainers connect to  
- Responsible for scheduling and coordinating batch delivery  

**Workers**
- `worker_count` — number of worker processes (parallel data loaders)  
- `cache_dir` — local directory where processed batches are stored  
- `worker_port_start` — starting port for worker fetch servers (used internally to serve batches to trainers)  

Workers are responsible for:
- reading data (e.g. from S3)  
- decoding and transforming samples  
- materializing batches and serving them to trainers  

---

#### Running with Custom Config

Override configuration via CLI:

    python -m batchflow.deployment.launch_batchflow \
      deployment.worker_nodes[0].worker_count=4 \
      deployment.coordinator.port=60051

---

### 3. Run the workload

#### BatchFlow (recommended)

    python -m experiments.run_experiment \
      system=batchflow \
      workload=multi_job_imagenet_4_models

This runs multiple training jobs concurrently against BatchFlow, simulating a multi-tenant training environment.

**What to observe:**

- batch reuse across jobs  
- scheduler behavior under contention  
- overall data throughput vs baseline  

---

#### (Optional) PyTorch baseline

    python -m experiments.run_experiment \
      system=pytorch \
      workload=multi_job_imagenet_4_models

---

## ⚙️ Example Workload

    name: multi_job_imagenet_4_models
    results_dir: results

    job_defaults:
      dataset_name: imagenet1k-sdl
      dataset_version: v1
      dataset_uri: s3://imagenet1k-sdl
      split: train
      region_name: us-west-2
      batch_size: 128
      num_steps: 200
      warmup_steps: 10
      learning_rate: 0.001
      shuffle: true
      drop_last: false
      device: auto
      use_amp: null

    jobs:
      - name: resnet18
        model_name: resnet18
        transform_name: imagenet_train
        seed: 123

      - name: mobilenet_v3_small
        model_name: mobilenet_v3_small
        transform_name: imagenet_train
        seed: 124

      - name: resnet50
        model_name: resnet50
        transform_name: imagenet_train
        seed: 125

      - name: vgg16
        model_name: vgg16
        transform_name: imagenet_train
        seed: 126

All jobs run **concurrently**, simulating a multi-tenant training environment.

---

## 📊 Outputs

Results are written to:

    exp_results/<workload_name>/<run_id>/

Each run includes:

- per-step metrics (`*.csv`)  
- aggregated summaries  
- resolved configuration (`config.yaml`)  

---

## 🔄 Overriding Configuration

    python -m experiments.run_experiment \
      system=batchflow \
      workload=multi_job_imagenet_4_models \
      workload.pytorch.num_workers=0 \
      workload.batchflow_client.prefetch_batches=8

---

## 📈 Expected Behavior

Under multi-job workloads, BatchFlow is designed to:

- improve data throughput compared to PyTorch DataLoader  
- reduce redundant data loading via batch reuse  
- maintain higher utilization under contention  

---

## 🧠 Notes

- BatchFlow must be running before experiments  
- PyTorch runs do not require external services  
- Workloads define experiment behavior  
- Systems define execution backends  

---