from __future__ import annotations

import io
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

"""
the old single _PrefetchWorker thread is replaced by a coordinator + N fetch/decode workers
the coordinator thread:
opens the job
polls coordinator
turns ready handles into fetch tasks
fetch/decode worker threads:
fetch batch payload over gRPC
decode payload
optionally pin memory
commit batch
put ready batch into the final queue
the iterator still consumes from one ready queue
logging still reports:
queue depth
produced/consumed
coordinator wait
fetch/decode/pin timings

"""

@dataclass
class TrainerRuntimeFeedbackState:
    data_bottleneck_percent: float = 0.0
    avg_data_time_sec: float = 0.0
    avg_compute_time_sec: float = 0.0
    avg_coordinator_wait_total_time_sec: float = 0.0
    avg_coordinator_pending_polls: float = 0.0


class ThreadSafeTrainerRuntimeFeedback:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = TrainerRuntimeFeedbackState()

    def update(
        self,
        *,
        data_bottleneck_percent: float,
        avg_data_time_sec: float,
        avg_compute_time_sec: float,
        avg_coordinator_wait_total_time_sec: float,
        avg_coordinator_pending_polls: float,
    ) -> None:
        with self._lock:
            self._state = TrainerRuntimeFeedbackState(
                data_bottleneck_percent=float(data_bottleneck_percent),
                avg_data_time_sec=float(avg_data_time_sec),
                avg_compute_time_sec=float(avg_compute_time_sec),
                avg_coordinator_wait_total_time_sec=float(avg_coordinator_wait_total_time_sec),
                avg_coordinator_pending_polls=float(avg_coordinator_pending_polls),
            )

    def snapshot(self) -> TrainerRuntimeFeedbackState:
        with self._lock:
            return TrainerRuntimeFeedbackState(
                data_bottleneck_percent=self._state.data_bottleneck_percent,
                avg_data_time_sec=self._state.avg_data_time_sec,
                avg_compute_time_sec=self._state.avg_compute_time_sec,
                avg_coordinator_wait_total_time_sec=self._state.avg_coordinator_wait_total_time_sec,
                avg_coordinator_pending_polls=self._state.avg_coordinator_pending_polls,
            )


@dataclass
class BatchFlowTorchConfig:
    coordinator_addr: str = "127.0.0.1:50051"

    job_id: str = ""
    dataset_id: str = "demo-dataset"
    dataset_version: str = "v1"
    pipeline_id: str = "default-pipeline"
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
    coordinator_timeout_seconds: Optional[float] = None
    prefetch_batches: int = 4
    queue_get_timeout_seconds: float = 0.5
    pin_memory: bool = True

    # new: trainer-side parallel fetch/decode workers
    parallel_fetch_workers: int = 8

    # logging / debug
    debug_log_interval_seconds: float = 2.0
    debug_log_every_n_batches: int = 20
    warn_on_queue_empty: bool = True


class coordinatorGrpcClient:
    def __init__(self, coordinator_addr: str) -> None:
        self.coordinator_addr = coordinator_addr
        self.channel: Optional[grpc.Channel] = None
        self.stub: Optional[batchflow_pb2_grpc.CoordinatorServiceStub] = None

    def connect(self) -> None:
        self.channel = grpc.insecure_channel(
            self.coordinator_addr,
            options=[
                ("grpc.max_send_message_length", 256 * 1024 * 1024),
                ("grpc.max_receive_message_length", 256 * 1024 * 1024),
            ],
        )
        self.stub = batchflow_pb2_grpc.CoordinatorServiceStub(self.channel)

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()
            self.channel = None
            self.stub = None

    def _require_stub(self) -> batchflow_pb2_grpc.CoordinatorServiceStub:
        if self.stub is None:
            raise RuntimeError("coordinatorGrpcClient is not connected")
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
            )
        )

    def get_next_batch(
        self,
        job_id: str,
        *,
        runtime_feedback: TrainerRuntimeFeedbackState | None = None,
        timeout_seconds: Optional[float] = None,
    ) -> batchflow_pb2.GetNextBatchResponse:
        req = batchflow_pb2.GetNextBatchRequest(job_id=job_id)

        if runtime_feedback is not None:
            req.runtime_feedback.data_bottleneck_percent = runtime_feedback.data_bottleneck_percent
            req.runtime_feedback.avg_data_time_sec = runtime_feedback.avg_data_time_sec
            req.runtime_feedback.avg_compute_time_sec = runtime_feedback.avg_compute_time_sec
            req.runtime_feedback.avg_coordinator_wait_total_time_sec = runtime_feedback.avg_coordinator_wait_total_time_sec
            req.runtime_feedback.avg_coordinator_pending_polls = runtime_feedback.avg_coordinator_pending_polls

        return self._require_stub().GetNextBatch(
            req,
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

    if "image" in first:
        images = torch.tensor([r["image"] for r in rows], dtype=torch.float32) / 255.0
        images = images.permute(0, 3, 1, 2).contiguous()
        labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)

        out = {
            "image": images,
            "label": labels,
            "sample_id": [str(r.get("sample_id", "")) for r in rows],
            "class_name": [str(r.get("class_name", "")) for r in rows],
            "source_uri": [str(r.get("source_uri", "")) for r in rows],
            "worker_io_time_sec": torch.tensor(
                [float(r.get("worker_io_time_sec", 0.0)) for r in rows],
                dtype=torch.float32,
            ),
            "worker_decode_time_sec": torch.tensor(
                [float(r.get("worker_decode_time_sec", 0.0)) for r in rows],
                dtype=torch.float32,
            ),
            "worker_transform_time_sec": torch.tensor(
                [float(r.get("worker_transform_time_sec", 0.0)) for r in rows],
                dtype=torch.float32,
            ),
            "batch_size": int(images.shape[0]),
            "batch_id": str(first.get("batch_id", "")),
            "batch_index": int(first.get("batch_index", -1)),
            "job_id": str(first.get("job_id", "")),
            "epoch": int(first.get("epoch", 0)),
            "rank": int(first.get("rank", 0)),
        }

        if "worker_stack_time_sec" in first:
            out["worker_stack_time_sec"] = float(first["worker_stack_time_sec"])
        if "worker_serialize_time_sec" in first:
            out["worker_serialize_time_sec"] = float(first["worker_serialize_time_sec"])

        return out

    x = torch.tensor([int(r["x"]) for r in rows], dtype=torch.long)
    x2 = torch.tensor([int(r["x2"]) for r in rows], dtype=torch.long)
    label = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)

    return {
        "x": x,
        "x2": x2,
        "label": label,
        "sample_id": [str(r.get("sample_id", "")) for r in rows],
        "batch_size": int(x.shape[0]),
        "batch_id": str(first.get("batch_id", "")),
        "batch_index": int(first.get("batch_index", -1)),
        "job_id": str(first.get("job_id", "")),
        "epoch": int(first.get("epoch", 0)),
        "rank": int(first.get("rank", 0)),
    }


def pin_memory_batch(obj: Any) -> Any:
    #only pin ig gpu is available; otherwise just return the original batch
    if not torch.cuda.is_available():
        return obj

    if torch.is_tensor(obj):
        return obj.pin_memory()
    if isinstance(obj, dict):
        return {k: pin_memory_batch(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [pin_memory_batch(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(pin_memory_batch(v) for v in obj)
    return obj


@dataclass
class _BatchItem:
    batch: dict[str, Any]


@dataclass
class _ErrorItem:
    error: BaseException


@dataclass
class _EndItem:
    pass


@dataclass
class _FetchTask:
    job_id: str
    batch_id: str
    batch_index: int
    fetch_host: str
    fetch_port: int
    fetch_key: str
    payload_format: str
    storage_class: int
    coordinator_wait_total_time_sec: float
    coordinator_rpc_time_sec: float
    coordinator_sleep_time_sec: float
    coordinator_pending_polls: int
    epoch: int
    rank: int


class _MultiThreadPrefetchWorker:
    def __init__(
        self,
        config: BatchFlowTorchConfig,
        *,
        prefetch_batches: int = 4,
        runtime_feedback: ThreadSafeTrainerRuntimeFeedback | None = None,
    ) -> None:
        self.config = config
        self.runtime_feedback = runtime_feedback

        self._ready_queue: queue.Queue[_BatchItem | _ErrorItem | _EndItem] = queue.Queue(
            maxsize=max(1, prefetch_batches)
        )
        self._task_queue: queue.Queue[_FetchTask | None] = queue.Queue(
            maxsize=max(1, prefetch_batches)
        )

        self._stop_event = threading.Event()
        self._coordinator_thread = threading.Thread(
            target=self._coordinator_loop,
            name="batchflow-prefetch-coordinator",
            daemon=True,
        )
        self._fetch_threads = [
            threading.Thread(
                target=self._fetch_worker_loop,
                name=f"batchflow-fetch-worker-{i}",
                daemon=True,
            )
            for i in range(max(1, self.config.parallel_fetch_workers))
        ]

        self._produced_batches = 0
        self._last_status_log_time = time.time()
        self._inflight_lock = threading.Lock()
        self._inflight_batches = 0
        self._coordinator_done = False
        self._end_sent = False

        self._coordinator_client: Optional[coordinatorGrpcClient] = None
        self._job_id: Optional[str] = None
        self._completed_normally = False
        self._cfg: Optional[BatchFlowTorchConfig] = None

    def start(self) -> None:
        for t in self._fetch_threads:
            t.start()
        self._coordinator_thread.start()

    def stop(self) -> None:
        self._stop_event.set()

        # unblock fetch workers
        for _ in self._fetch_threads:
            try:
                self._task_queue.put_nowait(None)
            except queue.Full:
                break

        self._coordinator_thread.join(timeout=5.0)
        for t in self._fetch_threads:
            t.join(timeout=5.0)

    def get_item(self, timeout_seconds: float):
        return self._ready_queue.get(timeout=timeout_seconds)

    def qsize(self) -> int:
        return self._ready_queue.qsize()

    def maxsize(self) -> int:
        return self._ready_queue.maxsize

    def _inc_inflight(self) -> None:
        with self._inflight_lock:
            self._inflight_batches += 1

    def _dec_inflight(self) -> None:
        with self._inflight_lock:
            self._inflight_batches -= 1

    def _get_inflight(self) -> int:
        with self._inflight_lock:
            return self._inflight_batches

    def _log_status(
        self,
        *,
        coordinator_wait_total_time_sec: float | None = None,
        coordinator_rpc_time_sec_total: float | None = None,
        coordinator_sleep_time_sec_total: float | None = None,
        pending_polls: int | None = None,
        fetch_time_sec: float | None = None,
        decode_time_sec: float | None = None,
        pin_time_sec: float | None = None,
    ) -> None:
        now = time.time()
        if now - self._last_status_log_time < self.config.debug_log_interval_seconds:
            return

        LOGGER.info(
            "[prefetch] produced=%d ready_queue=%d/%d task_queue=%d/%d inflight=%d wait=%.4f rpc=%.4f sleep=%.4f polls=%s fetch=%.4f decode=%.4f pin=%.4f",
            self._produced_batches,
            self._ready_queue.qsize(),
            self._ready_queue.maxsize,
            self._task_queue.qsize(),
            self._task_queue.maxsize,
            self._get_inflight(),
            float(coordinator_wait_total_time_sec or 0.0),
            float(coordinator_rpc_time_sec_total or 0.0),
            float(coordinator_sleep_time_sec_total or 0.0),
            str(pending_polls if pending_polls is not None else "-"),
            float(fetch_time_sec or 0.0),
            float(decode_time_sec or 0.0),
            float(pin_time_sec or 0.0),
        )
        self._last_status_log_time = now

    def _put_ready_item(self, item: _BatchItem | _ErrorItem | _EndItem) -> None:
        while not self._stop_event.is_set():
            try:
                self._ready_queue.put(item, timeout=0.2)
                return
            except queue.Full:
                LOGGER.debug(
                    "[prefetch] ready_queue full waiting queue=%d/%d",
                    self._ready_queue.qsize(),
                    self._ready_queue.maxsize,
                )
                continue

    def _put_task(self, task: _FetchTask) -> None:
        while not self._stop_event.is_set():
            try:
                self._task_queue.put(task, timeout=0.2)
                return
            except queue.Full:
                LOGGER.debug(
                    "[prefetch] task_queue full waiting queue=%d/%d",
                    self._task_queue.qsize(),
                    self._task_queue.maxsize,
                )
                continue
    
    def _decode_payload(self, payload: bytes, payload_format: str) -> dict[str, Any]:
        if payload_format == "torch_image_batch_v1":
            buf = io.BytesIO(payload)
            return torch.load(buf, map_location="cpu")

        if payload_format in {"json_rows_v1", "json_demo_batch_v1"}:
            decoded = json.loads(payload.decode("utf-8"))
            if not isinstance(decoded, list):
                raise TypeError(f"expected list payload, got {type(decoded).__name__}")
            return tensorize_rows(decoded)

        raise ValueError(f"unknown payload_format={payload_format}")

    def _resolve_storage_class_from_handle(self, handle) -> int:
        if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_CACHE:
            return batchflow_pb2.STORAGE_CLASS_REUSABLE
        if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_TRANSIENT:
            return batchflow_pb2.STORAGE_CLASS_TRANSIENT
        if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_FAILED:
            raise RuntimeError(f"coordinator returned failed batch handle: {handle}")
        if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_PENDING:
            raise RuntimeError(
                "internal error: pending handle reached final dispatch path; "
                f"handle={handle}"
            )

        mode_name = str(handle.delivery_mode)
        try:
            mode_name = batchflow_pb2.DeliveryMode.Name(handle.delivery_mode)
        except Exception:
            pass

        raise RuntimeError(
            "unexpected delivery mode returned by coordinator: "
            f"value={handle.delivery_mode} name={mode_name} handle={handle}"
        )

    def _maybe_send_end(self) -> None:
        if self._end_sent:
            return
        if self._coordinator_done and self._get_inflight() == 0 and self._task_queue.empty():
            self._end_sent = True
            self._put_ready_item(_EndItem())

    def _coordinator_loop(self) -> None:
        coordinator_client = coordinatorGrpcClient(self.config.coordinator_addr)
        self._coordinator_client = coordinator_client

        try:
            coordinator_client.connect()

            cfg = replace(
                self.config,
                job_id=self.config.job_id or f"torch-job-{uuid.uuid4().hex[:8]}",
            )
            self._cfg = cfg

            open_resp = coordinator_client.open_job(cfg)
            job_id = open_resp.job_id
            self._job_id = job_id

            LOGGER.info(
                "[prefetch] opened job job_id=%s prefetch=%d ready_queue=%d fetch_workers=%d",
                job_id,
                cfg.prefetch_batches,
                self._ready_queue.maxsize,
                len(self._fetch_threads),
            )

            max_pending_polls = 30_000

            while not self._stop_event.is_set():
                coordinator_wait_total_start = time.perf_counter()
                coordinator_rpc_time_sec_total = 0.0
                coordinator_sleep_time_sec_total = 0.0
                pending_polls = 0

                next_resp = None
                handle = None

                while True:
                    if self._stop_event.is_set():
                        return

                    coordinator_rpc_start = time.perf_counter()

                    feedback_snapshot = (
                        self.runtime_feedback.snapshot()
                        if self.runtime_feedback is not None
                        else None
                    )

                    next_resp = coordinator_client.get_next_batch(
                        job_id,
                        runtime_feedback=feedback_snapshot,
                        timeout_seconds=cfg.coordinator_timeout_seconds,
                    )

                    coordinator_rpc_time_sec_total += time.perf_counter() - coordinator_rpc_start

                    if next_resp.done:
                        self._coordinator_done = True
                        self._completed_normally = True
                        LOGGER.info(
                            "[prefetch] coordinator reported done job_id=%s produced=%d ready_queue=%d/%d inflight=%d",
                            job_id,
                            self._produced_batches,
                            self._ready_queue.qsize(),
                            self._ready_queue.maxsize,
                            self._get_inflight(),
                        )
                        self._maybe_send_end()
                        return

                    handle = next_resp.batch_handle

                    if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_PENDING:
                        pending_polls += 1
                        if pending_polls >= max_pending_polls:
                            raise TimeoutError(
                                f"batch remained pending too long for job_id={job_id}; "
                                f"last handle={handle}"
                            )

                        sleep_start = time.perf_counter()
                        time.sleep(cfg.request_poll_interval_seconds)
                        coordinator_sleep_time_sec_total += time.perf_counter() - sleep_start
                        continue

                    break

                if self._stop_event.is_set():
                    return

                if next_resp is None or handle is None:
                    raise RuntimeError("coordinator loop exited without a batch response")

                coordinator_wait_total_time_sec = (
                    time.perf_counter() - coordinator_wait_total_start
                )

                storage_class = self._resolve_storage_class_from_handle(handle)

                metadata = {kv.key: kv.value for kv in handle.metadata}
                host = metadata.get("fetch_host")
                port_str = metadata.get("fetch_port")
                key = metadata.get("fetch_key")
                payload_format = metadata.get("payload_format", "json_rows_v1")

                if not host or not port_str or not key:
                    raise RuntimeError(f"missing worker fetch metadata: {metadata}")

                task = _FetchTask(
                    job_id=job_id,
                    batch_id=handle.batch_id,
                    batch_index=(next_resp.batch_index if next_resp.has_batch_index else -1),
                    fetch_host=host,
                    fetch_port=int(port_str),
                    fetch_key=key,
                    payload_format=payload_format,
                    storage_class=storage_class,
                    coordinator_wait_total_time_sec=float(coordinator_wait_total_time_sec),
                    coordinator_rpc_time_sec=float(coordinator_rpc_time_sec_total),
                    coordinator_sleep_time_sec=float(coordinator_sleep_time_sec_total),
                    coordinator_pending_polls=int(pending_polls),
                    epoch=int(cfg.epoch),
                    rank=int(cfg.rank),
                )

                self._inc_inflight()
                self._put_task(task)

                if self._get_inflight() % max(1, cfg.debug_log_every_n_batches) == 0:
                    self._log_status(
                        coordinator_wait_total_time_sec=coordinator_wait_total_time_sec,
                        coordinator_rpc_time_sec_total=coordinator_rpc_time_sec_total,
                        coordinator_sleep_time_sec_total=coordinator_sleep_time_sec_total,
                        pending_polls=pending_polls,
                    )

        except BaseException as exc:
            if not self._stop_event.is_set():
                LOGGER.exception("BatchFlow prefetch coordinator failed")
                self._put_ready_item(_ErrorItem(error=exc))
                self._stop_event.set()
        finally:
            for _ in self._fetch_threads:
                try:
                    self._task_queue.put_nowait(None)
                except queue.Full:
                    break

    def _fetch_worker_loop(self) -> None:
        worker_fetch_client = WorkerFetchClient()
        coordinator_client = coordinatorGrpcClient(self.config.coordinator_addr)

        try:
            coordinator_client.connect()

            while not self._stop_event.is_set():
                try:
                    task = self._task_queue.get(timeout=0.2)
                except queue.Empty:
                    self._maybe_send_end()
                    continue

                if task is None:
                    self._maybe_send_end()
                    return

                try:
                    fetch_start = time.perf_counter()
                    payload = worker_fetch_client.fetch_batch(
                        host=task.fetch_host,
                        port=task.fetch_port,
                        key=task.fetch_key,
                        storage_class=task.storage_class,
                        timeout_seconds=self.config.fetch_timeout_seconds,
                    )
                    fetch_time_sec = time.perf_counter() - fetch_start

                    decode_start = time.perf_counter()
                    batch = self._decode_payload(payload, task.payload_format)
                    decode_time_sec = time.perf_counter() - decode_start

                    pin_time_sec = 0.0
                    if self.config.pin_memory:
                        pin_start = time.perf_counter()
                        batch = pin_memory_batch(batch)
                        pin_time_sec = time.perf_counter() - pin_start

                    batch["batch_id"] = task.batch_id
                    batch["batch_index"] = task.batch_index
                    batch["job_id"] = task.job_id
                    batch.setdefault("epoch", task.epoch)
                    batch.setdefault("rank", task.rank)
                    batch["batch_size"] = int(batch.get("batch_size", 0))

                    batch["fetch_time_sec"] = float(fetch_time_sec)
                    batch["coordinator_rpc_time_sec"] = float(task.coordinator_rpc_time_sec)
                    batch["coordinator_sleep_time_sec"] = float(task.coordinator_sleep_time_sec)
                    batch["coordinator_wait_total_time_sec"] = float(task.coordinator_wait_total_time_sec)
                    batch["coordinator_pending_polls"] = int(task.coordinator_pending_polls)
                    batch["trainer_decode_time_sec"] = float(decode_time_sec)
                    batch["trainer_pin_time_sec"] = float(pin_time_sec)
                    batch["prefetch_queue_size_before_put"] = int(self._ready_queue.qsize())

                    coordinator_client.commit_batch(
                        job_id=task.job_id,
                        batch_id=task.batch_id,
                        batch_index=task.batch_index,
                        timeout_seconds=self.config.coordinator_timeout_seconds,
                    )

                    self._put_ready_item(_BatchItem(batch=batch))
                    self._produced_batches += 1

                    if (
                        self._produced_batches % max(1, self.config.debug_log_every_n_batches) == 0
                        or self._ready_queue.qsize() == 0
                    ):
                        self._log_status(
                            coordinator_wait_total_time_sec=task.coordinator_wait_total_time_sec,
                            coordinator_rpc_time_sec_total=task.coordinator_rpc_time_sec,
                            coordinator_sleep_time_sec_total=task.coordinator_sleep_time_sec,
                            pending_polls=task.coordinator_pending_polls,
                            fetch_time_sec=fetch_time_sec,
                            decode_time_sec=decode_time_sec,
                            pin_time_sec=pin_time_sec,
                        )

                except BaseException as exc:
                    if not self._stop_event.is_set():
                        LOGGER.exception("BatchFlow fetch worker failed")
                        self._put_ready_item(_ErrorItem(error=exc))
                        self._stop_event.set()
                        return
                finally:
                    self._dec_inflight()
                    self._task_queue.task_done()
                    self._maybe_send_end()

        finally:
            worker_fetch_client.close()
            coordinator_client.close()

    def close_job(self) -> None:
        try:
            if self._coordinator_client is not None and self._job_id:
                self._coordinator_client.close_job(
                    job_id=self._job_id,
                    reason=(
                        "torch iterable dataset closed"
                        if not self._completed_normally
                        else "torch job completed"
                    ),
                    status=(
                        batchflow_pb2.JOB_STATUS_CANCELLED
                        if not self._completed_normally
                        else batchflow_pb2.JOB_STATUS_COMPLETED
                    ),
                    timeout_seconds=(
                        self._cfg.coordinator_timeout_seconds
                        if self._cfg is not None
                        else None
                    ),
                )
        except Exception:
            LOGGER.exception("failed to close BatchFlow job job_id=%s", self._job_id)
        finally:
            if self._coordinator_client is not None:
                self._coordinator_client.close()

    def shutdown(self) -> None:
        self.stop()
        self.close_job()


class BatchFlowIterator:
    def __init__(self, config: BatchFlowTorchConfig) -> None:
        self.config = config
        self.runtime_feedback = ThreadSafeTrainerRuntimeFeedback()
        self.prefetcher = _MultiThreadPrefetchWorker(
            config,
            prefetch_batches=config.prefetch_batches,
            runtime_feedback=self.runtime_feedback,
        )
        self._closed = False

        self._consumed_batches = 0
        self._queue_empty_events = 0
        self._last_status_log_time = time.time()

        self.prefetcher.start()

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
            avg_coordinator_wait_total_time_sec=avg_coordinator_wait_total_time_sec,
            avg_coordinator_pending_polls=avg_coordinator_pending_polls,
        )

    def _log_status(self) -> None:
        now = time.time()
        if now - self._last_status_log_time < self.config.debug_log_interval_seconds:
            return

        LOGGER.info(
            "[trainer] consumed=%d ready_queue=%d/%d queue_empty_events=%d",
            self._consumed_batches,
            self.prefetcher.qsize(),
            self.prefetcher.maxsize(),
            self._queue_empty_events,
        )
        self._last_status_log_time = now

    def __iter__(self) -> "BatchFlowIterator":
        return self

    def __next__(self):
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
                        "[trainer] queue empty waiting queue=%d/%d empty_events=%d",
                        self.prefetcher.qsize(),
                        self.prefetcher.maxsize(),
                        self._queue_empty_events,
                    )
                self._log_status()
                continue

            if isinstance(item, _BatchItem):
                self._consumed_batches += 1
                item.batch["trainer_queue_size_after_get"] = int(self.prefetcher.qsize())
                item.batch["trainer_queue_empty_events"] = int(self._queue_empty_events)
                self._log_status()
                return item.batch

            if isinstance(item, _EndItem):
                LOGGER.info(
                    "[trainer] received end item consumed=%d queue_empty_events=%d",
                    self._consumed_batches,
                    self._queue_empty_events,
                )
                self.close()
                raise StopIteration

            if isinstance(item, _ErrorItem):
                LOGGER.error(
                    "[trainer] received error item consumed=%d queue_empty_events=%d",
                    self._consumed_batches,
                    self._queue_empty_events,
                )
                self.close()
                raise item.error

            self.close()
            raise RuntimeError(f"unexpected queue item type: {type(item).__name__}")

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


class BatchFlowIterableDataset(IterableDataset):
    def __init__(self, config: BatchFlowTorchConfig) -> None:
        super().__init__()
        self.config = config

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is not None:
            raise RuntimeError(
                "BatchFlowIterableDataset must be used with "
                "DataLoader(..., batch_size=None, num_workers=0)"
            )
        return BatchFlowIterator(self.config)