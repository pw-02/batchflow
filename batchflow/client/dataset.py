import torch
from torch.utils.data import IterableDataset
import grpc
from batchflow.client.client import BatchFlowClient

def _is_dist():
    import torch.distributed as dist
    return dist.is_available() and dist.is_initialized()


class BatchFlowIterableDataset(IterableDataset):
    """
    Unified PyTorch IterableDataset for BatchFlow.
    Works with:
      - Single-process mode
      - Multi-worker DataLoader (num_workers > 0)
      - Distributed multi-GPU training (torchrun)
    """

    def __init__(self, server_address: str, job_name: str, dataset_name: str):
        super().__init__()
        self.server_address = server_address
        self.job_name = job_name
        self.dataset_name = dataset_name

        self.client = None
        self.job_id = None
        self.worker_id = None
        self._is_dist = _is_dist()
        self._rank = 0
        if self._is_dist:
            import torch.distributed as dist
            self._rank = dist.get_rank()

    # -----------------------------------------------------
    # Worker initialization hook (used only for num_workers>0)
    # -----------------------------------------------------
    def _init_worker_client(self, job_id: str, worker_id: int):
        """Called inside each DataLoader worker subprocess."""
        self.client = BatchFlowClient(self.server_address)
        self.job_id = job_id
        self.worker_id = f"worker_{worker_id}"

    # -----------------------------------------------------
    # Core iterator
    # -----------------------------------------------------
    def __iter__(self):
        import torch
        worker_info = torch.utils.data.get_worker_info()

        # 1️⃣ Detect DataLoader workers
        if worker_info is not None:
            worker_id = worker_info.id
            if self.client is None:
                raise RuntimeError(
                    "BatchFlowIterableDataset: client not initialized. "
                    "Use worker_init_fn to set job_id and client."
                )
        else:
            # No DataLoader workers -> single-thread or DDP process
            self.client = BatchFlowClient(self.server_address)

        # 2️⃣ Create or attach to job depending on context
        if self.job_id is None:
            if self._is_dist:
                import torch.distributed as dist
                if self._rank == 0:
                    # rank 0 creates the job
                    self.job_id = self.client.create_job(self.job_name, self.dataset_name)
                dist.barrier()
                if self._rank != 0:
                    # other ranks attach
                    self.job_id = self.client.attach_job(self.job_name, f"rank_{self._rank}")
            else:
                # single-process fallback
                self.job_id = self.client.create_job(self.job_name, self.dataset_name)

        # 3️⃣ Stream batches from the server
        while True:
            try:
                resp = self.client.next_batch(self.job_id)
            except grpc.RpcError as e:
                print(f"[BatchFlowDataset] gRPC error: {e}")
                break

            batch = resp.batch
            if not batch or not getattr(batch, "samples", None):
                break

            # ⚙️ Transform / decode each sample
            data, labels = [], []
            for s in batch.samples:
                data.append(self._load_sample(s.path))
                labels.append(s.label)

            yield torch.tensor(data), torch.tensor(labels)

    # -----------------------------------------------------
    # Optional: user-defined data loading logic
    # -----------------------------------------------------
    def _load_sample(self, path):
        # Example: implement local/S3 fetching or decode from cache
        # For simplicity: just return dummy placeholder
        return [0.0] * 10  # replace with real loading logic
