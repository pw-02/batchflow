from batchflow.client.client import BatchFlowClient
from batchflow.client.dataset import BatchFlowIterableDataset
import torch
# Single-GPU / CPU Training
# dataset = BatchFlowIterableDataset("localhost:50051", "exp1", "cifar10")
# loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=0)


# Create job once in main process
# Multi-Worker DataLoader (num_workers>0)
client = BatchFlowClient("localhost:50051")
shared_job_id = client.create_job("exp1", "cifar10")

def worker_init_fn(worker_id):
    worker_info = torch.utils.data.get_worker_info()
    ds = worker_info.dataset
    ds._init_worker_client(shared_job_id, worker_id)

dataset = BatchFlowIterableDataset("localhost:50051", "exp1", "cifar10")
loader = torch.utils.data.DataLoader(dataset, num_workers=4, worker_init_fn=worker_init_fn)

# Distributed Multi-GPU (DDP)
#torchrun --nproc_per_node=4 train.py
#dataset = BatchFlowIterableDataset("localhost:50051", "exp1", "cifar10")
#loader = DataLoader(dataset, num_workers=2)
#Rank 0 will create the job, others attach automatically.

