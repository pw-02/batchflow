from __future__ import annotations

import logging
import queue
import time
from typing import Any

from torch.utils.data import IterableDataset, get_worker_info

from batchflow.integrations.pytorch.config import (
    BatchFlowTorchConfig,
    ThreadSafeTrainerRuntimeFeedback,
)
from batchflow.integrations.pytorch.prefetcher import (
    BatchItem,
    EndItem,
    ErrorItem,
    MultiThreadBatchFlowPrefetcher,
)


LOGGER = logging.getLogger("batchflow.integrations.pytorch.dataset")


class BatchFlowIterator:
    def __init__(self, config: BatchFlowTorchConfig) -> None:
        self.config = config
        self.runtime_feedback = ThreadSafeTrainerRuntimeFeedback()

        self.prefetcher = MultiThreadBatchFlowPrefetcher(
            config,
            runtime_feedback=self.runtime_feedback,
        )

        self._closed = False
        self._consumed_batches = 0
        self._queue_empty_events = 0
        self._last_status_log_time = time.time()

        self.prefetcher.start()

    def __iter__(self) -> "BatchFlowIterator":
        return self

    def __next__(self) -> dict[str, Any]:
        if self._closed:
            raise StopIteration

        while True:
            try:
                item = self.prefetcher.get_item(
                    timeout_seconds=self.config.queue_get_timeout_seconds
                )
            except queue.Empty:
                self._queue_empty_events += 1

                if self.config.warn_on_queue_empty:
                    LOGGER.warning(
                        f"BatchFlow torch queue empty "
                        f"consumed_batches={self._consumed_batches} "
                        f"ready_queue={self.prefetcher.qsize()}/"
                        f"{self.prefetcher.maxsize()} "
                        f"empty_events={self._queue_empty_events}"
                    )

                self._log_status()
                continue

            if isinstance(item, BatchItem):
                self._consumed_batches += 1
                item.batch["trainer_queue_size_after_get"] = int(
                    self.prefetcher.qsize()
                )
                item.batch["trainer_queue_empty_events"] = int(
                    self._queue_empty_events
                )
                self._log_status()
                return item.batch

            if isinstance(item, EndItem):
                LOGGER.info(
                    f"BatchFlow torch iterator received end "
                    f"consumed_batches={self._consumed_batches} "
                    f"queue_empty_events={self._queue_empty_events}"
                )
                self.close()
                raise StopIteration

            if isinstance(item, ErrorItem):
                LOGGER.error(
                    f"BatchFlow torch iterator received error "
                    f"consumed_batches={self._consumed_batches} "
                    f"queue_empty_events={self._queue_empty_events}"
                )
                self.close()
                raise item.error

            self.close()
            raise RuntimeError(f"unexpected queue item type: {type(item).__name__}")

    def update_runtime_feedback(
        self,
        *,
        data_bottleneck_percent: float,
        avg_data_time_sec: float,
        avg_compute_time_sec: float,
        avg_coordinator_wait_total_time_sec: float,
        avg_coordinator_pending_polls: float,
    ) -> None:
        self.runtime_feedback.update(
            data_bottleneck_percent=data_bottleneck_percent,
            avg_data_time_sec=avg_data_time_sec,
            avg_compute_time_sec=avg_compute_time_sec,
            avg_coordinator_wait_total_time_sec=(
                avg_coordinator_wait_total_time_sec
            ),
            avg_coordinator_pending_polls=avg_coordinator_pending_polls,
        )

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True
        self.prefetcher.shutdown()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _log_status(self) -> None:
        now = time.time()

        if now - self._last_status_log_time < self.config.debug_log_interval_seconds:
            return

        LOGGER.info(
            f"BatchFlow torch trainer status "
            f"consumed_batches={self._consumed_batches} "
            f"ready_queue={self.prefetcher.qsize()}/{self.prefetcher.maxsize()} "
            f"queue_empty_events={self._queue_empty_events}"
        )

        self._last_status_log_time = now


class BatchFlowIterableDataset(IterableDataset):
    def __init__(self, config: BatchFlowTorchConfig) -> None:
        super().__init__()
        self.config = config

    def __iter__(self) -> BatchFlowIterator:
        worker_info = get_worker_info()

        if worker_info is not None:
            raise RuntimeError(
                "BatchFlowIterableDataset currently requires "
                "DataLoader(..., batch_size=None, num_workers=0). "
                "PyTorch worker sharding can be added later."
            )

        return BatchFlowIterator(self.config)