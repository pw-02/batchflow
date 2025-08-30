from collections import deque

class SimulatedDLTJob:
    def __init__(
        self,
        id: str,
        gpu_time_per_batch: float,
        batches_per_job: int,
        num_workers: int,
        max_queue: int
    ):
        self.id = id
        self.gpu_time_per_batch = gpu_time_per_batch
        self.batches_per_job = batches_per_job
        self.num_batches_processed = 0
        self.prepared_batches = deque()
        self.num_workers = num_workers
        self.max_queue = max_queue

        # --- Metrics ---
        self.total_runtime = 0.0
        self.cache_hit_count = 0
        self.cache_miss_count = 0
        self.last_gpu_end_time = 0.0
        self.data_wait_time = 0.0
        self.cache_poll_time = 0.0
        self.dataload_time = 0.0   # ⬅ total dataloading time
        self.compute_time = 0.0    # ⬅ total compute time
        # --- Internal bookkeeping ---
        self._batch_request_time = {}  # ⬅ batch_id → time job first requested it



    def __lt__(self, other):
        return self.gpu_time_per_batch < other.gpu_time_per_batch

    @property
    def is_complete(self) -> bool:
        return self.num_batches_processed >= self.batches_per_job
