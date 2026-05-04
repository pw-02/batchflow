from __future__ import annotations

import logging
import queue
import time
from typing import Any

from torch.utils.data import IterableDataset, get_worker_info

from batchflow.integrations.pytorch.config import (
    BatchFlowTorchConfig,
    TrainerRuntimeMetricsBuffer,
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
        config.validate()

        self.config = config
        self.runtime_metrics = TrainerRuntimeMetricsBuffer()

        self.prefetcher = MultiThreadBatchFlowPrefetcher(
            config,
            runtime_metrics=self.runtime_metrics,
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
                    timeout_seconds=self.config.ready_queue_timeout_seconds,
                )
            except queue.Empty:
                self._queue_empty_events += 1

                if self.config.log_trainer_waits:
                    LOGGER.warning(
                        "BatchFlow torch ready queue empty "
                        "consumed_batches=%s ready_queue=%s/%s empty_events=%s",
                        self._consumed_batches,
                        self.prefetcher.qsize(),
                        self.prefetcher.maxsize(),
                        self._queue_empty_events,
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
                    "BatchFlow torch iterator received end "
                    "consumed_batches=%s queue_empty_events=%s",
                    self._consumed_batches,
                    self._queue_empty_events,
                )
                self.close()
                raise StopIteration

            if isinstance(item, ErrorItem):
                LOGGER.error(
                    "BatchFlow torch iterator received error "
                    "consumed_batches=%s queue_empty_events=%s",
                    self._consumed_batches,
                    self._queue_empty_events,
                )
                self.close()
                raise item.error

            self.close()
            raise RuntimeError(f"unexpected queue item type: {type(item).__name__}")

    def update_runtime_metrics(
        self,
        *,
        data_bottleneck_percent: float,
        avg_data_time_sec: float,
        avg_compute_time_sec: float,
        avg_coordinator_wait_total_time_sec: float,
        avg_coordinator_pending_polls: float,
    ) -> None:
        self.runtime_metrics.update(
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
        if self.config.log_every_n_batches > 0:
            if self._consumed_batches % self.config.log_every_n_batches == 0:
                LOGGER.info(
                    "BatchFlow torch trainer progress "
                    "consumed_batches=%s ready_queue=%s/%s empty_events=%s",
                    self._consumed_batches,
                    self.prefetcher.qsize(),
                    self.prefetcher.maxsize(),
                    self._queue_empty_events,
                )
                return

        if self.config.log_interval_seconds <= 0:
            return

        now = time.time()

        if now - self._last_status_log_time < self.config.log_interval_seconds:
            return

        LOGGER.info(
            "BatchFlow torch trainer status "
            "consumed_batches=%s ready_queue=%s/%s empty_events=%s",
            self._consumed_batches,
            self.prefetcher.qsize(),
            self.prefetcher.maxsize(),
            self._queue_empty_events,
        )

        self._last_status_log_time = now


class BatchFlowIterableDataset(IterableDataset):
    def __init__(self, config: BatchFlowTorchConfig) -> None:
        super().__init__()
        config.validate()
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