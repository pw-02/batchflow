import torch
from torch.utils.data import IterableDataset, get_worker_info
from dataclasses import dataclass
from typing import Optional
from batchflow.client.fetcher_torch import BatchFetcherTorch
import torchvision.transforms as T

@dataclass
class DataloadMetrics:
    batch_id: str
    fetch_time: float
    transform_time: float
    cache_hit: bool
    grpc_overhead: float
    total_time: float
    worker_id: Optional[int] = None


class BatchFlowTorchDataset(IterableDataset):
    def __init__(self, 
                job_id,
                dataset_path,
                grpc_host, 
                grpc_port,
                cache_host, 
                cache_port,
                transform_dict,
                batches_per_epoch):
        
        self.transform_dict = transform_dict
        self.batches_per_epoch = batches_per_epoch
        self.fetcher_args = {
            "job_id": job_id,
            "dataset_path": dataset_path,
            "grpc_host": grpc_host,
            "grpc_port": grpc_port,
            "cache_host": cache_host,
            "cache_port": cache_port}


    def __iter__(self):
        worker_info = get_worker_info()
        fetcher = BatchFetcherTorch(**self.fetcher_args, transform=self.transform_dict)

        if worker_info is None:
            start = 0
            end = self.batches_per_epoch
        else:
            per_worker = self.batches_per_epoch // worker_info.num_workers
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = (start + per_worker if worker_id != worker_info.num_workers - 1
                   else self.batches_per_epoch)


        for _ in range(start, end):
            batch = fetcher.fetch_batch()
            inputs = batch["inputs"]
            labels = batch["labels"]
            metrics = DataloadMetrics(
                batch_id=batch["batch_id"],
                fetch_time=batch["fetch_time"],
                transform_time=batch["transform_time"],
                cache_hit=batch["cache_hit"],
                grpc_overhead=batch["grpc_overhead"],
                total_time=batch["total_time"],
                worker_id=worker_info.id if worker_info else None
            )
            yield (inputs, labels), metrics
    
   
    def __len__(self):
        return self.batches_per_epoch