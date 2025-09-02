import logging
import torch
import numpy as np
from batchflow.core.batch_manager import BatchManager
from batchflow.core.args import DatasetConfig


class BatchPrefetcher:
    """
    Background thread that keeps a queue of decoded batches ready for the training loop.
    """
    import queue, threading

    def __init__(self, manager, job_id: str, prefetch=4):
        self.manager = manager
        self.job_id = job_id
        self.prefetch = prefetch
        self.queue = self.queue.Queue(maxsize=prefetch)
        self.stop_flag = False
        self.thread = self.threading.Thread(target=self._worker, daemon=True)

    def start(self):
        self.thread.start()

    def _worker(self):
        while not self.stop_flag:
            batch, should_cache, status = self.manager.assign_next_batch_to_job(self.job_id)
            if batch is None:  # no more work
                break

            # 🔑 Do CPU-heavy decode / preprocess if needed
            decoded = self._decode_batch(batch)

            # Block until consumer takes something if queue is full
            self.queue.put((decoded, batch.batch_id, should_cache, status))

    def _decode_batch(self, batch):
        # Example decode: assume samples may be numpy or bytes
        if isinstance(batch.samples, bytes):
            return np.frombuffer(batch.samples, dtype=np.uint8)
        else:
            return np.array(batch.samples)

    def next(self):
        """Blocking get for next ready batch."""
        return self.queue.get()

    def stop(self):
        self.stop_flag = True
        self.thread.join()


if __name__ == "__main__":
    # --- Setup logging ---
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("test")

    # --- Dataset configuration (CIFAR10 example) ---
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

    # --- Create central manager ---
    manager = BatchManager(logger, dataset_cfg, cache_host="localhost", cache_port=6379)

    # --- Register one job ---
    job_id = manager.register_job("jobA")

    # --- Wrap in prefetcher ---
    prefetcher = BatchPrefetcher(manager, job_id, prefetch=8)
    prefetcher.start()

    # --- Simulate training loop ---
    seen_samples = 0
    for step in range(20):  # just a few steps for demo
        samples, batch_id, should_cache, status = prefetcher.next()

        # convert to tensor & push to GPU
        x = torch.tensor(samples, device="cuda", dtype=torch.float32)

        print(f"Step {step}: batch={batch_id}, "
              f"cache_on_miss={should_cache}, status={status}, "
              f"shape={x.shape}")

        seen_samples += len(samples)

    print(f"Total samples processed: {seen_samples}")
    prefetcher.stop()
