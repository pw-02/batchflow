# train_with_workers.py
import time
import torch
from torch.utils.data import DataLoader
from batchflow.client.client import BatchFlowClient
from batchflow.client.dataset import BatchFlowIterableDataset


def main():
    # Strongly recommended with gRPC on Linux; default on Windows/macOS.
    SERVER_ADDR = "localhost:50051"
    DATASET_NAME = "cifar10"
    dataset = BatchFlowIterableDataset.from_server(SERVER_ADDR, DATASET_NAME)
    # Create a client in the main process for reporting metrics


    # 3) DataLoader with multiple workers; each will init its own gRPC client
    loader = DataLoader(dataset, num_workers=2, batch_size=None)
    
    metrics_client = BatchFlowClient(SERVER_ADDR)
    job_id = dataset.job_id

    # # Simulate training loop
    for step, (data, labels) in enumerate(loader):
        t0 = time.perf_counter()

        # ===== Simulate training step =====
        gpu_start = time.perf_counter()
        time.sleep(0.05)  # placeholder for model.forward/backward
        gpu_end = time.perf_counter()
        # ==================================

        gpu_time = gpu_end - gpu_start
        total_iter_time = gpu_end - t0

        # "Data stall" is time spent waiting for next batch
        # In PyTorch DataLoader, that's effectively total_iter_time - gpu_time
        data_stall = max(total_iter_time - gpu_time, 0.0)

        print(f"[Step {step}] Data stall: {data_stall:.4f}s  GPU time: {gpu_time:.4f}s")

        # Report to BatchFlow
        try:
            metrics_client.report_metrics(job_id, data_stall, gpu_time)
        except Exception as e:
            print(f"[Metrics] Failed to send metrics: {e}")

        if step >= 50:
            break

    metrics_client.close()


if __name__ == "__main__":
    main()