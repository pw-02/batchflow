from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any, Optional

import grpc
import torch
from torch.utils.data import IterableDataset, get_worker_info

from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc

LOGGER = logging.getLogger("batchflow.trainer.pytorch")


@dataclass
class BatchFlowTorchConfig:
    planner_addr: str = "127.0.0.1:50051"

    job_id: str = ""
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
    fetch_timeout_seconds: Optional[float] = None

    # Kept for compatibility with your older demo/config style.
    planner_timeout_seconds: Optional[float] = None
    prefetch_batches: int = 4
    queue_get_timeout_seconds: float = 0.5


class PlannerGrpcClient:
    def __init__(self, planner_addr: str) -> None:
        self.planner_addr = planner_addr
        self.channel: Optional[grpc.Channel] = None
        self.stub: Optional[batchflow_pb2_grpc.PlannerServiceStub] = None

    def connect(self) -> None:
        self.channel = grpc.insecure_channel(
            self.planner_addr,
            options=[
                ("grpc.max_send_message_length", 256 * 1024 * 1024),
                ("grpc.max_receive_message_length", 256 * 1024 * 1024),
            ],
        )
        self.stub = batchflow_pb2_grpc.PlannerServiceStub(self.channel)

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()
            self.channel = None
            self.stub = None

    def _require_stub(self) -> batchflow_pb2_grpc.PlannerServiceStub:
        if self.stub is None:
            raise RuntimeError("PlannerGrpcClient is not connected")
        return self.stub

    def open_job(self, config: BatchFlowTorchConfig) -> batchflow_pb2.OpenJobResponse:
        return self._require_stub().OpenJob(
            batchflow_pb2.OpenJobRequest(
                job_id=config.job_id,
                dataset_id=config.dataset_id,
                dataset_version=config.dataset_version,
                pipeline_id=config.pipeline_id,
                pipeline_version=config.pipeline_version,
                epoch=config.epoch,
                rank=config.rank,
                world_size=config.world_size,
                batch_size=config.batch_size,
                drop_last=config.drop_last,
                shuffle=config.shuffle,
                seed=config.seed,
                lookahead_batches=config.lookahead_batches,
            )
        )

    def get_next_batch(
        self,
        job_id: str,
        *,
        timeout_seconds: Optional[float] = None,
    ) -> batchflow_pb2.GetNextBatchResponse:
        return self._require_stub().GetNextBatch(
            batchflow_pb2.GetNextBatchRequest(job_id=job_id),
            timeout=timeout_seconds,
        )

    def commit_batch(
        self,
        *,
        job_id: str,
        batch_id: str,
        batch_index: int,
        timeout_seconds: Optional[float] = None,
    ) -> batchflow_pb2.CommitBatchResponse:
        return self._require_stub().CommitBatch(
            batchflow_pb2.CommitBatchRequest(
                job_id=job_id,
                batch_id=batch_id,
                batch_index=batch_index,
            ),
            timeout=timeout_seconds,
        )

    def close_job(
        self,
        *,
        job_id: str,
        reason: str,
        status: int = batchflow_pb2.JOB_STATUS_CANCELLED,
        timeout_seconds: Optional[float] = None,
    ) -> batchflow_pb2.CloseJobResponse:
        return self._require_stub().CloseJob(
            batchflow_pb2.CloseJobRequest(
                job_id=job_id,
                reason=reason,
                status=status,
            ),
            timeout=timeout_seconds,
        )


class WorkerFetchClient:
    def __init__(self) -> None:
        self._channels: dict[str, grpc.Channel] = {}
        self._stubs: dict[str, batchflow_pb2_grpc.WorkerDataServiceStub] = {}

    def fetch_batch(
        self,
        *,
        host: str,
        port: int,
        key: str,
        storage_class: int,
        timeout_seconds: Optional[float] = None,
    ) -> bytes:
        addr = f"{host}:{port}"
        stub = self._get_stub(addr)

        resp = stub.FetchBatch(
            batchflow_pb2.FetchBatchRequest(
                key=key,
                storage_class=storage_class,
            ),
            timeout=timeout_seconds,
        )
        return resp.payload

    def close(self) -> None:
        for channel in self._channels.values():
            channel.close()
        self._channels.clear()
        self._stubs.clear()

    def _get_stub(self, addr: str) -> batchflow_pb2_grpc.WorkerDataServiceStub:
        if addr not in self._stubs:
            channel = grpc.insecure_channel(
                addr,
                options=[
                    ("grpc.max_send_message_length", 256 * 1024 * 1024),
                    ("grpc.max_receive_message_length", 256 * 1024 * 1024),
                ],
            )
            self._channels[addr] = channel
            self._stubs[addr] = batchflow_pb2_grpc.WorkerDataServiceStub(channel)
        return self._stubs[addr]


def _require_row_fields(rows: list[dict[str, Any]], required: tuple[str, ...]) -> None:
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TypeError(f"Row {i} is not a dict: {type(row).__name__}")
        missing = [field for field in required if field not in row]
        if missing:
            raise KeyError(f"Row {i} missing required fields: {missing}")


def tensorize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "batch_size": 0,
            "batch_id": "",
            "batch_index": -1,
            "job_id": "",
            "epoch": 0,
            "rank": 0,
        }

    first = rows[0]

    # -------------------------------------------------------------------------
    # Image path (S3 ImageFolder worker payload)
    # -------------------------------------------------------------------------
    if "image" in first:
        _require_row_fields(rows, ("image", "label", "sample_id"))

        images = torch.tensor([r["image"] for r in rows], dtype=torch.float32) / 255.0
        images = images.permute(0, 3, 1, 2).contiguous()  # NHWC -> NCHW
        labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)

        return {
            "image": images,
            "label": labels,
            "sample_id": [str(r["sample_id"]) for r in rows],
            "class_name": [str(r.get("class_name", "")) for r in rows],
            "source_uri": [str(r.get("source_uri", "")) for r in rows],
            "batch_size": int(images.shape[0]),
            "batch_id": str(first.get("batch_id", "")),
            "batch_index": int(first.get("batch_index", -1)),
            "job_id": str(first.get("job_id", "")),
            "epoch": int(first.get("epoch", 0)),
            "rank": int(first.get("rank", 0)),
        }

    # -------------------------------------------------------------------------
    # Synthetic / tabular demo path
    # -------------------------------------------------------------------------
    _require_row_fields(rows, ("x", "x2", "label", "sample_id"))

    x = torch.tensor([int(r["x"]) for r in rows], dtype=torch.long)
    x2 = torch.tensor([int(r["x2"]) for r in rows], dtype=torch.long)
    label = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)

    return {
        "x": x,
        "x2": x2,
        "label": label,
        "sample_id": [str(r["sample_id"]) for r in rows],
        "batch_size": int(x.shape[0]),
        "batch_id": str(first.get("batch_id", "")),
        "batch_index": int(first.get("batch_index", -1)),
        "job_id": str(first.get("job_id", "")),
        "epoch": int(first.get("epoch", 0)),
        "rank": int(first.get("rank", 0)),
    }


@dataclass
class _BatchItem:
    batch: dict[str, Any]


@dataclass
class _ErrorItem:
    error: BaseException


@dataclass
class _EndItem:
    pass


class _PrefetchWorker:
    def __init__(
        self,
        config: BatchFlowTorchConfig,
        *,
        prefetch_batches: int = 4,
    ) -> None:
        self.config = config
        self._queue: queue.Queue[_BatchItem | _ErrorItem | _EndItem] = queue.Queue(
            maxsize=max(1, prefetch_batches)
        )
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="batchflow-prefetch",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5.0)

    def get_item(
        self,
        timeout_seconds: float,
    ) -> _BatchItem | _ErrorItem | _EndItem:
        return self._queue.get(timeout=timeout_seconds)

    def _put_item(self, item: _BatchItem | _ErrorItem | _EndItem) -> None:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def _run(self) -> None:
        planner_client = PlannerGrpcClient(self.config.planner_addr)
        worker_fetch_client = WorkerFetchClient()

        job_id: Optional[str] = None
        completed_normally = False

        try:
            planner_client.connect()

            cfg = replace(
                self.config,
                job_id=self.config.job_id or f"torch-job-{uuid.uuid4().hex[:8]}",
            )

            open_resp = planner_client.open_job(cfg)
            job_id = open_resp.job_id

            LOGGER.info(
                "opened BatchFlow torch job job_id=%s next_batch_index=%s",
                job_id,
                getattr(open_resp, "next_batch_index", None),
            )

            pending_polls = 0
            max_pending_polls = 300

            while not self._stop_event.is_set():
                next_resp = planner_client.get_next_batch(
                    job_id,
                    timeout_seconds=cfg.planner_timeout_seconds,
                )

                if next_resp.done:
                    LOGGER.info("BatchFlow dataset done job_id=%s", job_id)
                    completed_normally = True
                    self._put_item(_EndItem())
                    return

                handle = next_resp.batch_handle
                # print(f"Batch_id={handle.batch_id} delivery_mode={handle.delivery_mode}")

                

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_PENDING:
                    pending_polls += 1
                    if pending_polls >= max_pending_polls:
                        raise TimeoutError(
                            f"batch remained pending too long for job_id={job_id}; "
                            f"last handle={handle}"
                        )
                    if pending_polls == 1 or pending_polls % 50 == 0:
                        LOGGER.debug(
                            "batch pending job_id=%s poll_count=%s",
                            job_id,
                            pending_polls,
                        )
                    time.sleep(cfg.request_poll_interval_seconds)
                    continue

                pending_polls = 0

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_FAILED:
                    raise RuntimeError(
                        f"planner returned failed batch handle for job_id={job_id}: {handle}"
                    )

                if handle.delivery_mode not in (
                    batchflow_pb2.DELIVERY_MODE_CACHE,
                    batchflow_pb2.DELIVERY_MODE_TRANSIENT,
                ):
                    raise RuntimeError(
                        f"unexpected delivery mode={handle.delivery_mode} for job_id={job_id}"
                    )

                metadata = {kv.key: kv.value for kv in handle.metadata}
                host = metadata.get("fetch_host")
                port_str = metadata.get("fetch_port")
                key = metadata.get("fetch_key")

                if not host or not port_str or not key:
                    raise RuntimeError(
                        f"missing worker fetch metadata for job_id={job_id}: {metadata}"
                    )

                try:
                    port = int(port_str)
                except ValueError as exc:
                    raise RuntimeError(
                        f"invalid fetch_port in metadata for job_id={job_id}: {port_str!r}"
                    ) from exc

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_CACHE:
                    storage_class = batchflow_pb2.STORAGE_CLASS_REUSABLE
                else:
                    storage_class = batchflow_pb2.STORAGE_CLASS_TRANSIENT

                payload = worker_fetch_client.fetch_batch(
                    host=host,
                    port=port,
                    key=key,
                    storage_class=storage_class,
                    timeout_seconds=cfg.fetch_timeout_seconds,
                )

                try:
                    decoded = json.loads(payload.decode("utf-8"))
                except Exception as exc:
                    raise RuntimeError(
                        f"failed to decode batch payload for job_id={job_id}, "
                        f"batch_id={handle.batch_id}"
                    ) from exc

                if not isinstance(decoded, list):
                    raise TypeError(
                        f"expected list payload for job_id={job_id}, "
                        f"batch_id={handle.batch_id}, got {type(decoded).__name__}"
                    )

                rows: list[dict[str, Any]] = decoded
                batch = tensorize_rows(rows)

                batch_index = next_resp.batch_index if next_resp.has_batch_index else -1

                # Attach planner-side metadata even if worker payload omitted it.
                batch["batch_id"] = handle.batch_id
                batch["batch_index"] = batch_index
                batch["job_id"] = job_id
                batch.setdefault("epoch", cfg.epoch)
                batch.setdefault("rank", cfg.rank)
                batch["batch_size"] = int(batch.get("batch_size", len(rows)))

                planner_client.commit_batch(
                    job_id=job_id,
                    batch_id=handle.batch_id,
                    batch_index=batch_index,
                    timeout_seconds=cfg.planner_timeout_seconds,
                )

                self._put_item(_BatchItem(batch=batch))

        except BaseException as exc:
            LOGGER.exception("BatchFlow prefetch worker failed")
            self._put_item(_ErrorItem(error=exc))
        finally:
            try:
                if job_id:
                    planner_client.close_job(
                        job_id=job_id,
                        reason=(
                            "torch iterable dataset closed"
                            if not completed_normally
                            else "torch job completed"
                        ),
                        status=(
                            batchflow_pb2.JOB_STATUS_CANCELLED
                            if not completed_normally
                            else batchflow_pb2.JOB_STATUS_COMPLETED
                        ),
                        timeout_seconds=self.config.planner_timeout_seconds,
                    )
            except Exception:
                LOGGER.exception("failed to close BatchFlow job job_id=%s", job_id)
            finally:
                worker_fetch_client.close()
                planner_client.close()


class BatchFlowIterableDataset(IterableDataset):
    """
    PyTorch IterableDataset wrapper around BatchFlow.

    Important:
      - This dataset yields FULL BATCHES, not individual samples.
      - Use DataLoader(..., batch_size=None, num_workers=0).
      - Background prefetch is handled internally.
    """

    def __init__(
        self,
        config: BatchFlowTorchConfig,
        *,
        prefetch_batches: Optional[int] = None,
        queue_get_timeout_seconds: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.prefetch_batches = (
            config.prefetch_batches if prefetch_batches is None else prefetch_batches
        )
        self.queue_get_timeout_seconds = (
            config.queue_get_timeout_seconds
            if queue_get_timeout_seconds is None
            else queue_get_timeout_seconds
        )

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is not None:
            raise RuntimeError(
                "BatchFlowIterableDataset must be used with "
                "DataLoader(..., batch_size=None, num_workers=0)"
            )

        prefetcher = _PrefetchWorker(
            self.config,
            prefetch_batches=self.prefetch_batches,
        )
        prefetcher.start()

        try:
            while True:
                try:
                    item = prefetcher.get_item(
                        timeout_seconds=self.queue_get_timeout_seconds
                    )
                except queue.Empty:
                    continue

                if isinstance(item, _BatchItem):
                    yield item.batch
                    continue

                if isinstance(item, _EndItem):
                    break

                if isinstance(item, _ErrorItem):
                    raise item.error

                raise RuntimeError(f"unexpected queue item type: {type(item).__name__}")
        finally:
            prefetcher.stop()