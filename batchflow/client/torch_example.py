# train_with_workers.py
import time
import torch
from torch.utils.data import DataLoader
from batchflow.client.batchflow_client import BatchFlowClient
from batchflow.client.bf_torchdataset import BatchFlowIterableDataset


def main():
    # Strongly recommended with gRPC on Linux; default on Windows/macOS.
    SERVER_ADDR = "localhost:50051"
    DATASET_NAME = "cifar10"
    DRY_RUN = False
    NUM_WORKERS = 0
    EPOCHS = 1
    dataset = BatchFlowIterableDataset.from_server(server_address=SERVER_ADDR, dataset_name=DATASET_NAME, dry_run=DRY_RUN)
    # Create a client in the main process for reporting metrics

    # 3) DataLoader with multiple workers; each will init its own gRPC client
    loader = DataLoader(dataset, num_workers=NUM_WORKERS, batch_size=None)
    
    metrics_client = BatchFlowClient(SERVER_ADDR)
    job_id = dataset.job_id
    first_step_completed_time = None

    step_timer = time.perf_counter()
    # # Simulate training loop
    for epoch in range(EPOCHS):
        print(f"--- Epoch {epoch} ---")
        total_batches = 0
        for batch_idx, (batch, metrics) in enumerate(loader):
            total_batches += 1
        
            batch_inputs, batch_labels = batch
            data_stall_time = time.perf_counter() - step_timer

            # ===== Simulate training step =====
            gpu_start = time.perf_counter()
            time.sleep(0.2)  # placeholder for model.forward/backward
            gpu_end = time.perf_counter()
            # ==================================
            gpu_time = gpu_end - gpu_start

            if first_step_completed_time is None:
                first_step_completed_time = time.perf_counter()
                throughput = 0.0
            else:
                elapsed = time.perf_counter() - first_step_completed_time
                if total_batches > 0:
                    throughput = (total_batches) / elapsed if elapsed > 0 else 0

            print(
                f"[Train] #{batch_idx:<4d} | id:{metrics.batch_id:<12} | "
                f"fetch:{metrics.fetch_time:>5.3f}s | transform:{metrics.transform_time:>5.3f}s | "
                f"gpu:{gpu_time:>5.3f}s | stall:{data_stall_time:>5.3f}s | "
                f"hit:{metrics.cache_hit!s:<5} | throughput:{throughput:>6.2f} batches/s"
            )

            step_timer = time.perf_counter()

            # Report to BatchFlow
            try:
                metrics_client.report_metrics(job_id, data_stall, gpu_time)
            except Exception as e:
                print(f"[Metrics] Failed to send metrics: {e}")

    metrics_client.close()


if __name__ == "__main__":
    main()