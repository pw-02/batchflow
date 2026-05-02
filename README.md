# BatchFlow

BatchFlow is a distributed data-loading and batch orchestration system for machine learning training pipelines.  
It decouples data preparation from training, enabling scalable, on-demand batch generation, reuse of data across jobs, and efficient delivery of batches to training processes (referred to as *trainers*).

---

## 🏗️ Deployment Modes (Overview)

BatchFlow supports multiple deployment configurations depending on your setup.

### Collocated (Single-Node)

- Coordinator, workers, and trainers run on the same machine  
- Used in:
  - Quick Start examples  
  - Local experiments  

This is the simplest setup and requires no additional infrastructure when using the local synthetic dataset. For real workloads, access to a dataset in Amazon S3 is required. See `datasets/prepare_datasets.md` for instructions on preparing and uploading datasets (ImageNet, Open Images, COCO).

---

### Disaggregated (Multi-Node)

- Coordinator, workers, and trainers run on different machines  
- Workers can be scaled independently  
- Trainers connect to a remote coordinator  
---

> 📌 **Note:**  
> The examples below use the **collocated (single-node)** setup for simplicity.

<!-- > This README focuses on local (collocated) execution.  
> Distributed deployment configurations will be documented in a future section. -->
---

## 🚀 Quick Start

The examples below run BatchFlow end-to-end on a single machine, including:

- a **coordinator**
- one or more **workers**
- one or more **trainers**

These are intended to quickly validate your setup and syntheticnstrate the system.

---

### 1. Run with Local synthetic Dataset

    python batchflow/dev/run_pytorch_training_synthetic_local.py

**What this does:**

- Uses a synthetic dataset (`memory://synthetic`)  
- Starts:
  - 1 coordinator  
  - 2 workers  
  - 1 trainer  
- Runs a small end-to-end PyTorch training loop  

---

### 2. Run with S3 Dataset

    python batchflow/dev/run_pytorch_training_synthetic_s3.py \
      --prefix-uri s3://your-bucket/path

**What this does:**

- Builds a dataset manifest from the specified S3 prefix  
- Workers fetch, decode, and process images in parallel  
- Batches are materialized and served to the trainer  

> 📦 **Dataset setup:**  
> See `datasets/prepare_datasets.md` for instructions on preparing and uploading datasets (ImageNet, Open Images, COCO) to S3.

---

### 3. Run Multiple Trainers

    python batchflow/dev/run_pytorch_training_synthetic_local.py \
      --num-trainers 2 \
      --num-workers 2

**What this does:**

- Launches multiple training jobs concurrently  
- Workers process and share batches across trainers  
- syntheticnstrates batch reuse and scheduler behavior under contention  
---

### 4. Outputs

Quick start synthetics write per-trainer CSV metrics to `synthetic_results/`.

For example:

    synthetic_results/
      synthetic_dataset_metrics_<run_id>/trainer-0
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