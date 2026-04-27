from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from batchflow.cache.local_store import LocalCacheStore
from batchflow.common.models import DeliveryMode
from batchflow.coordinator.service import (
    CommitBatchRequest,
    GetNextBatchRequest,
    OpenJobRequest,
    coordinatorService,
)

LOGGER = logging.getLogger("batchflow.trainer")


@dataclass
class TrainerConfig:
    job_id: str

    dataset_id: str = "demo-dataset"
    dataset_version: str = "v1"
    pipeline_id: str = "demo-pipeline"
    pipeline_version: str = "v1"

    epoch: int = 0
    rank: int = 0
    world_size: int = 1
    batch_size: int = 4
    drop_last: bool = False
    shuffle: bool = True
    seed: int = 123
    lookahead_batches: int = 16

    request_poll_interval_seconds: float = 0.2
    commit_delay_seconds: float = 0.01


class TrainerClient:
    """
    Plain-Python trainer client for the coordinator-centric architecture.

    Flow:
      - open a job
      - repeatedly ask coordinator for next batch
      - if READY, fetch payload from LocalCacheStore path
      - consume / inspect
      - commit progress
    """

    def __init__(
        self,
        *,
        config: TrainerConfig,
        coordinator_service: coordinatorService,
        cache_store: LocalCacheStore,
    ) -> None:
        self.config = config
        self.coordinator_service = coordinator_service
        self.cache_store = cache_store

    def open_job(self) -> None:
        resp = self.coordinator_service.open_job(
            OpenJobRequest(
                job_id=self.config.job_id,
                dataset_id=self.config.dataset_id,
                dataset_version=self.config.dataset_version,
                pipeline_id=self.config.pipeline_id,
                pipeline_version=self.config.pipeline_version,
                epoch=self.config.epoch,
                rank=self.config.rank,
                world_size=self.config.world_size,
                batch_size=self.config.batch_size,
                drop_last=self.config.drop_last,
                shuffle=self.config.shuffle,
                seed=self.config.seed,
                lookahead_batches=self.config.lookahead_batches,
                metadata={},
            )
        )
        LOGGER.info("trainer opened job job_id=%s next_batch_index=%s", resp.job_id, resp.next_batch_index)

    def run_until_done(self) -> None:
        self.open_job()

        while True:
            resp = self.coordinator_service.get_next_batch(GetNextBatchRequest(job_id=self.config.job_id))
            handle = resp.batch_handle

            if resp.metadata and resp.metadata.get("done"):
                LOGGER.info("trainer finished job_id=%s", self.config.job_id)
                break

            if handle.delivery_mode == DeliveryMode.PENDING:
                time.sleep(self.config.request_poll_interval_seconds)
                continue

            if handle.delivery_mode in (DeliveryMode.CACHE, DeliveryMode.TRANSIENT):
                rows = self._fetch_rows(handle.location)

                LOGGER.info(
                    "trainer received job_id=%s batch_id=%s batch_index=%s mode=%s rows=%s",
                    self.config.job_id,
                    handle.batch_id,
                    resp.batch_index,
                    handle.delivery_mode.value,
                    len(rows),
                )

                if rows:
                    LOGGER.info("trainer preview first_row=%s", rows[0])

                time.sleep(self.config.commit_delay_seconds)

                self.coordinator_service.commit_batch(
                    CommitBatchRequest(
                        job_id=self.config.job_id,
                        batch_id=handle.batch_id,
                        batch_index=resp.batch_index if resp.batch_index is not None else 0,
                    )
                )
                continue

            raise RuntimeError(f"unexpected delivery mode: {handle.delivery_mode}")

    def _fetch_rows(self, location: str) -> list[dict[str, Any]]:
        payload = self.cache_store.get_bytes(location)
        return json.loads(payload.decode("utf-8"))


def make_default_trainer(
    *,
    coordinator_service: coordinatorService,
    cache_root: str,
    job_id: Optional[str] = None,
) -> TrainerClient:
    worker_id = "shared-local-store"
    cache_store = LocalCacheStore(root_dir=cache_root, worker_id=worker_id)

    config = TrainerConfig(
        job_id=job_id or f"job-{uuid.uuid4().hex[:8]}",
    )

    return TrainerClient(
        config=config,
        coordinator_service=coordinator_service,
        cache_store=cache_store,
    )