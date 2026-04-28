# BatchFlow

BatchFlow is a distributed data-loading and batch orchestration system for machine learning training pipelines.  
It decouples data preparation from training, enabling scalable batch materialization, cross-job reuse, and efficient data delivery to trainers.

---

## 🚀 Quick Start

The examples below run BatchFlow end-to-end on a single machine, including:
- a **coordinator**
- one or more **workers**
- one or more **trainers**

These are intended to help you quickly understand the system and validate your setup.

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
      --prefix-uri s3://your-bucket/path
#### What this does

- Builds a dataset manifest from S3
- Workers fetch and decode image data
- Trainer consumes batches during training

> 📦 **Dataset setup:**  
> See `datasets/prepare_datasets.md` for instructions on preparing and uploading datasets (ImageNet, Open Images, COCO) to S3.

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

<!-- Each file includes:
- training loss
- step time
- data vs compute time
- throughput (samples/sec) -->

---

## ➡️ Next: Running Real Experiments

For real experiments, you will typically:
- use S3-backed datasets (see `datasets/prepare_datasets.md`)
- scale the number of workers and trainers
- tune scheduler parameters for your workload
- integrate BatchFlow into your training pipeline

Further sections describe:
- configuration and deployment
- scheduler behavior and tuning
- scaling across machines