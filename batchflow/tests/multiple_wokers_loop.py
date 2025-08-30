import logging
import random
from pyparsing import Iterator
import redis
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from torch.utils.data import IterableDataset, DataLoader
from batchflow.core.batch_manager import BatchManager
from batchflow.core.args import DatasetConfig
import torch
import torch.multiprocessing as mp
from batchflow.core.batch import Batch, BatchCacheStatus


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test")


# Dataset configuration
dataset_cfg = DatasetConfig(
    name="cifar10",
    type="image_folder",
    path="s3://sdl-cifar10/train",
    batch_size=32,
    num_partitions=2,
    shuffle=True,
    drop_last=False,
    pipeline={"resize": [32, 32]},
)

# Define global variables for shared objects
manager = None
job_id = None


# Worker function to initialize shared BatchManager and process batches
def worker_init_fn(worker_id):
    """Initialize BatchManager for each worker."""
    global manager, job_id
    # Initialize the BatchManager for each worker independently
    manager = BatchManager(logger, dataset_cfg, cache_host="localhost", cache_port=6379)
    job_id = manager.register_job("jobA")


class BatchFlowTorchDataset(IterableDataset):
    """
    IterableDataset wrapper around BatchManager.
    Each iteration yields a tuple (samples, batch_id, cache_on_miss, status).
    """
    def __init__(self, job_id: str):
        super().__init__()
        self.job_id = job_id

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        while True:
            batch, cache_on_miss, status = manager.assign_next_batch_to_job(self.job_id)
            if batch is None:  # No more data
                break
            # Yield the actual samples along with some metadata for debugging
            yield {
                "samples": list(batch.samples),  # convert list of samples -> tensor
                "batch_id": batch.batch_id,
                "cache_on_miss": cache_on_miss,
                "status": status,
            }


def main():
    # Register one training job
    job_id = "jobA"

    # Wrap in PyTorch Dataset
    torch_dataset = BatchFlowTorchDataset(job_id)

    # Standard PyTorch DataLoader with multiprocessing
    dataloader = DataLoader(
        torch_dataset,
        batch_size=None,
        num_workers=2,  # Use more than one worker
        worker_init_fn=worker_init_fn,  # Initialize workers with manager
    )

    for i, batch in enumerate(dataloader):
        print(f"Step {i}: {batch['batch_id']} ")
        if i > 10:  # Just run a few steps for testing
            break


if __name__ == "__main__":
    # Set the multiprocessing start method to spawn to avoid any issues with multiprocessing
    mp.set_start_method("spawn", force=True)
    main()
