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
    DRY_RUN = True
    NUM_WORKERS = 0
    dataset = BatchFlowIterableDataset.from_server(server_address=SERVER_ADDR, dataset_name=DATASET_NAME, dry_run=DRY_RUN)
    # Create a client in the main process for reporting metrics


    # 3) DataLoader with multiple workers; each will init its own gRPC client
    loader = DataLoader(dataset, num_workers=NUM_WORKERS, batch_size=None)
    
    metrics_client = BatchFlowClient(SERVER_ADDR)
    job_id = dataset.job_id
    start_time = time.perf_counter()
    step_timer = time.perf_counter()
    # # Simulate training loop
    for batch_idx, (batch, metrics) in enumerate(loader):
    
        batch_inputs, batch_labels = batch
        data_stall_time = time.perf_counter() - step_timer

        # ===== Simulate training step =====
        gpu_start = time.perf_counter()
        time.sleep(0.05)  # placeholder for model.forward/backward
        gpu_end = time.perf_counter()
        # ==================================
        gpu_time = gpu_end - gpu_start

        print(   
            f"[Train] Batch {batch_idx} |"
            f" batch_id: {metrics.batch_id} |"
            f" fetch:{metrics.fetch_time:.2f}s |"
            f" transform:{metrics.transform_time:.2f}s |"
            f" gpu:{gpu_time:.2f}s |"
            f" data_stall:{data_stall_time:.2f}s |"
            f" hit:{metrics.cache_hit} |"
            f" batches/s:{(batch_idx+1) / start_time if start_time > 0 else 0:.5f}"
        )

        step_timer = time.perf_counter()

        # Report to BatchFlow
        # try:
        #     metrics_client.report_metrics(job_id, data_stall, gpu_time)
        # except Exception as e:
        #     print(f"[Metrics] Failed to send metrics: {e}")

        if batch_idx >= 500:
            break

    metrics_client.close()


if __name__ == "__main__":
    main()