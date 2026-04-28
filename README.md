# BatchFlow

BatchFlow is a distributed data-loading and batch orchestration system for machine learning training pipelines.  
It decouples data preparation from training, enabling scalable batch materialization, cross-job reuse, and efficient data delivery to trainers.

---

## 🚀 Quick Start

This guide shows how to run BatchFlow locally using the provided development scripts.

Each script launches:
- a **coordinator**
- one or more **workers**
- one or more **trainers**

No external infrastructure is required.

---

### 1. Run with Local Demo Dataset

    python run_pytorch_training_demo_local.py

#### What this does

- Uses a synthetic dataset (`memory://demo`)
- Starts:
  - 1 coordinator
  - 2 workers
  - 1 trainer
- Runs a small end-to-end PyTorch training loop

---

### 2. Run with S3 Dataset

    python run_pytorch_training_demo_s3.py \
      --prefix-uri s3://your-bucket/path \
      --region-name us-west-2

#### What this does

- Builds a dataset manifest from S3
- Workers fetch, decode and transform image data
- Trainer consumes real batches during training

---

### 3. Run Multiple Trainers (Cache Reuse Demo)

    python run_pytorch_training_demo_local.py \
      --num-trainers 2 \
      --num-workers 2

#### What this demonstrates

- Batch reuse across multiple jobs
- Scheduler behavior under contention
- Improved efficiency via shared caching

---

### 4. Outputs

#### Metrics

Per-trainer metrics are written to:

    demo_results/
      *_trainer-0.csv
      *_trainer-1.csv
---

## ➡️ Next: Running Real Experiments

The quick start scripts above are designed for local development and debugging.

For real experiments, you will typically:
- run on larger datasets (e.g. S3-backed)
- increase the number of workers and trainers
- tune scheduler parameters for your workload
- integrate BatchFlow into your training pipeline

See the next section for:
- detailed configuration options
- scaling guidance
- scheduler tuning recommendations