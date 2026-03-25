from __future__ import annotations

import io
import json
import logging
import socket
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor


from dataclasses import dataclass
from typing import Any, Dict, Optional

import grpc
import torch
from PIL import Image

from batchflow.cache.local_store import LocalCacheStore
from batchflow.common.models import StorageClass
from batchflow.common.s3io import read_s3_bytes
from batchflow.common.transforms import build_image_transform
from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc

LOGGER = logging.getLogger("batchflow.worker.grpc")


@dataclass
class WorkerConfig:
    worker_id: str
    planner_addr: str = "127.0.0.1:50051"
    hostname: str = socket.gethostname()
    capabilities: list[str] | None = None

    fetch_host: str = "127.0.0.1"
    fetch_port: int = 0

    poll_interval_seconds: float = 0.5
    heartbeat_interval_seconds: float = 2.0
    records_per_second: float = 0.0
    enable_simulated_delay: bool = False

    transient_ttl_seconds: int = 60

    transform_name: str = "resize_224_uint8"
    simulated_processing_delay_ms: float = 0.0

    # New: threaded per-batch S3 fetch
    s3_threads: int = 2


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

    def register_worker(
        self,
        *,
        worker_id: str,
        hostname: str,
        capabilities: list[str] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> batchflow_pb2.RegisterWorkerResponse:
        assert self.stub is not None
        return self.stub.RegisterWorker(
            batchflow_pb2.RegisterWorkerRequest(
                worker_id=worker_id,
                hostname=hostname,
                capabilities=list(capabilities or []),
                metadata=[
                    batchflow_pb2.KeyValue(key=str(k), value=str(v))
                    for k, v in (metadata or {}).items()
                ],
            )
        )

    def heartbeat_worker(self, worker_id: str) -> batchflow_pb2.HeartbeatWorkerResponse:
        assert self.stub is not None
        return self.stub.HeartbeatWorker(
            batchflow_pb2.HeartbeatWorkerRequest(worker_id=worker_id)
        )

    def poll_materialization_task(
        self,
        worker_id: str,
    ) -> batchflow_pb2.PollMaterializationTaskResponse:
        assert self.stub is not None
        return self.stub.PollMaterializationTask(
            batchflow_pb2.PollMaterializationTaskRequest(worker_id=worker_id)
        )

    def complete_materialization_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        location: str,
        size_bytes: int,
        storage_class: int,
        expires_at_ms: int = 0,
        metadata: dict[str, str] | None = None,
    ) -> batchflow_pb2.CompleteMaterializationTaskResponse:
        assert self.stub is not None
        return self.stub.CompleteMaterializationTask(
            batchflow_pb2.CompleteMaterializationTaskRequest(
                task_id=task_id,
                worker_id=worker_id,
                location=location,
                size_bytes=size_bytes,
                storage_class=storage_class,
                expires_at_ms=expires_at_ms,
                metadata=[
                    batchflow_pb2.KeyValue(key=str(k), value=str(v))
                    for k, v in (metadata or {}).items()
                ],
            )
        )

    def fail_materialization_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        reason: str,
    ) -> batchflow_pb2.FailMaterializationTaskResponse:
        assert self.stub is not None
        return self.stub.FailMaterializationTask(
            batchflow_pb2.FailMaterializationTaskRequest(
                task_id=task_id,
                worker_id=worker_id,
                reason=reason,
            )
        )


class WorkerDataService(batchflow_pb2_grpc.WorkerDataServiceServicer):
    def __init__(self, cache_store: LocalCacheStore) -> None:
        self.cache_store = cache_store

    def FetchBatch(self, request, context):
        try:
            storage_class = _storage_class_proto_to_model(request.storage_class)
            key = request.key

            if storage_class == StorageClass.REUSABLE:
                meta = self.cache_store.get_metadata(key, StorageClass.REUSABLE)
                if meta is None:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"reusable batch not found: {key}")
                payload = self.cache_store.get_bytes(meta["location"])
            elif storage_class == StorageClass.TRANSIENT:
                meta = self.cache_store.get_metadata(key, StorageClass.TRANSIENT)
                if meta is None:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"transient batch not found: {key}")
                payload = self.cache_store.get_bytes(meta["location"])
            else:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"invalid storage class: {request.storage_class}")

            return batchflow_pb2.FetchBatchResponse(
                key=key,
                storage_class=request.storage_class,
                payload=payload,
            )
        except grpc.RpcError:
            raise
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))


class WorkerRuntime:
    def __init__(
        self,
        *,
        config: WorkerConfig,
        planner_client: PlannerGrpcClient,
        cache_store: LocalCacheStore,
    ) -> None:
        self.config = config
        self.planner_client = planner_client
        self.cache_store = cache_store

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_heartbeat = 0.0

        self._data_server: Optional[grpc.Server] = None

    def start(self) -> None:
        self._start_data_plane_server()

        self.planner_client.connect()
        self.planner_client.register_worker(
            worker_id=self.config.worker_id,
            hostname=self.config.hostname,
            capabilities=self.config.capabilities or ["image", "jsonl", "local-cache", "grpc-fetch"],
            metadata={
                "fetch_host": self.config.fetch_host,
                "fetch_port": str(self.config.fetch_port),
                "transform_name": self.config.transform_name,
                "simulated_processing_delay_ms": str(self.config.simulated_processing_delay_ms),
                "s3_threads": str(self.config.s3_threads),
            },
        )

        self._thread = threading.Thread(
            target=self._run_loop,
            name=self.config.worker_id,
            daemon=True,
        )
        self._thread.start()
        LOGGER.info(
            "grpc worker started worker_id=%s fetch_addr=%s:%s s3_threads=%s",
            self.config.worker_id,
            self.config.fetch_host,
            self.config.fetch_port,
            self.config.s3_threads,
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

        if self._data_server is not None:
            self._data_server.stop(0)

        self.planner_client.close()
        LOGGER.info("grpc worker stopped worker_id=%s", self.config.worker_id)

    def _start_data_plane_server(self) -> None:
        server = grpc.server(
            ThreadPoolExecutor(max_workers=8),
            options=[
                ("grpc.max_send_message_length", 256 * 1024 * 1024),
                ("grpc.max_receive_message_length", 256 * 1024 * 1024),
            ],
        )
        batchflow_pb2_grpc.add_WorkerDataServiceServicer_to_server(
            WorkerDataService(self.cache_store),
            server,
        )
        bind_addr = f"{self.config.fetch_host}:{self.config.fetch_port}"
        server.add_insecure_port(bind_addr)
        server.start()
        self._data_server = server

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            task_id: Optional[str] = None

            try:
                self._maybe_heartbeat()

                resp = self.planner_client.poll_materialization_task(self.config.worker_id)
                if not resp.has_task:
                    time.sleep(self.config.poll_interval_seconds)
                    continue

                task = resp.task
                spec = task.batch_spec
                task_id = task.task_id

                LOGGER.info(
                    "worker_id=%s materializing task_id=%s batch_id=%s job_id=%s batch_index=%s storage_class=%s",
                    self.config.worker_id,
                    task.task_id,
                    spec.batch_id,
                    spec.job_id,
                    spec.batch_index,
                    task.storage_class,
                )

                payload, payload_format = self._materialize_payload(spec)

                if task.storage_class == batchflow_pb2.STORAGE_CLASS_REUSABLE:
                    self.cache_store.put_reusable(
                        spec.cache_key,
                        payload,
                        metadata={
                            "batch_id": spec.batch_id,
                            "job_id": spec.job_id,
                            "batch_index": spec.batch_index,
                            "payload_format": payload_format,
                        },
                    )
                    fetch_key = spec.cache_key
                    expires_at_ms = 0
                elif task.storage_class == batchflow_pb2.STORAGE_CLASS_TRANSIENT:
                    self.cache_store.put_transient(
                        spec.batch_id,
                        payload,
                        ttl_seconds=self.config.transient_ttl_seconds,
                        metadata={
                            "batch_id": spec.batch_id,
                            "job_id": spec.job_id,
                            "batch_index": spec.batch_index,
                            "payload_format": payload_format,
                        },
                    )
                    fetch_key = spec.batch_id
                    meta = self.cache_store.get_metadata(spec.batch_id, StorageClass.TRANSIENT)
                    expires_at_ms = int(meta["expires_at_ms"]) if meta and meta.get("expires_at_ms") else 0
                else:
                    raise ValueError(f"unknown storage_class={task.storage_class}")

                self.planner_client.complete_materialization_task(
                    task_id=task.task_id,
                    worker_id=self.config.worker_id,
                    location=f"grpc://{self.config.fetch_host}:{self.config.fetch_port}",
                    size_bytes=len(payload),
                    storage_class=task.storage_class,
                    expires_at_ms=expires_at_ms,
                    metadata={
                        "fetch_host": self.config.fetch_host,
                        "fetch_port": str(self.config.fetch_port),
                        "fetch_key": fetch_key,
                        "payload_format": payload_format,
                    },
                )

                LOGGER.info(
                    "worker_id=%s completed task_id=%s batch_id=%s fetch_key=%s payload_format=%s",
                    self.config.worker_id,
                    task.task_id,
                    spec.batch_id,
                    fetch_key,
                    payload_format,
                )

                self.cache_store.cleanup_expired_transient()

            except Exception as exc:
                LOGGER.exception("worker_id=%s failed in loop: %s", self.config.worker_id, exc)
                if task_id is not None:
                    try:
                        self.planner_client.fail_materialization_task(
                            task_id=task_id,
                            worker_id=self.config.worker_id,
                            reason=str(exc),
                        )
                    except Exception:
                        LOGGER.exception("worker_id=%s failed to report task failure", self.config.worker_id)
                time.sleep(self.config.poll_interval_seconds)

    def _maybe_heartbeat(self) -> None:
        now = time.time()
        if now - self._last_heartbeat >= self.config.heartbeat_interval_seconds:
            self.planner_client.heartbeat_worker(self.config.worker_id)
            self._last_heartbeat = now

    def _proto_kv_to_dict(self, items) -> Dict[str, str]:
        return {kv.key: kv.value for kv in items}

    def _materialize_payload(self, spec: batchflow_pb2.BatchSpec) -> tuple[bytes, str]:
        if self.config.enable_simulated_delay and self.config.records_per_second > 0:
            simulated_delay = len(spec.ordered_samples) / self.config.records_per_second
            time.sleep(simulated_delay)

        sample_metas = [self._proto_kv_to_dict(sample.metadata) for sample in spec.ordered_samples]
        all_image_s3 = all(
            str(sample.source_uri).startswith("s3://") and meta.get("format") == "image"
            for sample, meta in zip(spec.ordered_samples, sample_metas)
        )

        if all_image_s3:
            return self._materialize_image_batch_binary(spec, sample_metas), "torch_image_batch_v1"

        rows: list[Dict[str, Any]] = []
        for sample in spec.ordered_samples:
            try:
                shard_num = int(sample.shard_id.split("-")[-1])
            except Exception:
                shard_num = 0

            x = int(sample.offset) + shard_num * 1000
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "shard_id": sample.shard_id,
                    "offset": int(sample.offset),
                    "x": x,
                    "x2": x * 2,
                    "label": x % 3,
                    "batch_id": spec.batch_id,
                    "batch_index": int(spec.batch_index),
                    "job_id": spec.job_id,
                    "epoch": int(spec.epoch),
                    "rank": int(spec.rank),
                }
            )

        return json.dumps(rows, separators=(",", ":")).encode("utf-8"), "json_rows_v1"

    def _fetch_one_sample(
        self,
        sample: batchflow_pb2.SampleRef,
        *,
        region_name: str | None = None,
    ) -> tuple[batchflow_pb2.SampleRef, bytes, float]:
        io_start = time.perf_counter()
        raw = read_s3_bytes(sample.source_uri, region_name=region_name)
        worker_io_time_sec = time.perf_counter() - io_start
        return sample, raw, worker_io_time_sec

    def _materialize_image_batch_binary(
        self,
        spec: batchflow_pb2.BatchSpec,
        sample_metas: list[Dict[str, str]],
    ) -> bytes:
        transform_name = sample_metas[0].get("transform_name", self.config.transform_name)
        delay_ms = float(
            sample_metas[0].get(
                "simulated_processing_delay_ms",
                str(self.config.simulated_processing_delay_ms),
            )
        )
        transform = build_image_transform(transform_name, delay_ms=delay_ms)

        # Threaded S3 fetch
        if self.config.s3_threads <= 1:
            fetched = [
                self._fetch_one_sample(sample)
                for sample in spec.ordered_samples
            ]
        else:
            with ThreadPoolExecutor(max_workers=self.config.s3_threads) as executor:
                fetched = list(
                    executor.map(self._fetch_one_sample, spec.ordered_samples)
                )

        images: list[torch.Tensor] = []
        labels: list[int] = []
        sample_ids: list[str] = []
        class_names: list[str] = []
        source_uris: list[str] = []

        worker_io_times: list[float] = []
        worker_decode_times: list[float] = []
        worker_transform_times: list[float] = []

        sample_meta_by_id = {
            sample.sample_id: meta
            for sample, meta in zip(spec.ordered_samples, sample_metas)
        }

        for sample, raw, worker_io_time_sec in fetched:
            sample_meta = sample_meta_by_id[sample.sample_id]

            decode_start = time.perf_counter()
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            worker_decode_time_sec = time.perf_counter() - decode_start

            transform_start = time.perf_counter()
            image_tensor = transform(image)
            worker_transform_time_sec = time.perf_counter() - transform_start

            images.append(image_tensor)
            labels.append(int(sample_meta["label"]))
            sample_ids.append(sample.sample_id)
            class_names.append(sample_meta.get("class_name", ""))
            source_uris.append(sample.source_uri)

            worker_io_times.append(worker_io_time_sec)
            worker_decode_times.append(worker_decode_time_sec)
            worker_transform_times.append(worker_transform_time_sec)

        image_batch = torch.stack(images, dim=0)
        label_batch = torch.tensor(labels, dtype=torch.long)

        batch_payload = {
            "image": image_batch,
            "label": label_batch,
            "sample_id": sample_ids,
            "class_name": class_names,
            "source_uri": source_uris,
            "worker_io_time_sec": torch.tensor(worker_io_times, dtype=torch.float32),
            "worker_decode_time_sec": torch.tensor(worker_decode_times, dtype=torch.float32),
            "worker_transform_time_sec": torch.tensor(worker_transform_times, dtype=torch.float32),
            "batch_size": len(images),
            "batch_id": spec.batch_id,
            "batch_index": int(spec.batch_index),
            "job_id": spec.job_id,
            "epoch": int(spec.epoch),
            "rank": int(spec.rank),
        }

        buf = io.BytesIO()
        torch.save(batch_payload, buf)
        return buf.getvalue()


def _storage_class_proto_to_model(value: int):
    if value == batchflow_pb2.STORAGE_CLASS_REUSABLE:
        return StorageClass.REUSABLE
    if value == batchflow_pb2.STORAGE_CLASS_TRANSIENT:
        return StorageClass.TRANSIENT
    raise ValueError(f"unknown storage_class={value}")


def make_default_worker(
    *,
    planner_addr: str,
    cache_root: str,
    worker_id: Optional[str] = None,
    fetch_host: str = "127.0.0.1",
    fetch_port: int = 60061,
    transform_name: str = "resize_224_uint8",
    simulated_processing_delay_ms: float = 0.0,
    enable_simulated_delay: bool = False,
    records_per_second: float = 0.0,
    s3_threads: int = 2,
) -> "WorkerRuntime":
    worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
    cache_store = LocalCacheStore(root_dir=cache_root, worker_id=worker_id)
    config = WorkerConfig(
        worker_id=worker_id,
        planner_addr=planner_addr,
        fetch_host=fetch_host,
        fetch_port=fetch_port,
        transform_name=transform_name,
        simulated_processing_delay_ms=simulated_processing_delay_ms,
        enable_simulated_delay=enable_simulated_delay,
        records_per_second=records_per_second,
        s3_threads=s3_threads,
    )
    planner_client = PlannerGrpcClient(planner_addr=planner_addr)

    return WorkerRuntime(
        config=config,
        planner_client=planner_client,
        cache_store=cache_store,
    )