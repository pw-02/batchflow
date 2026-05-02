from __future__ import annotations

import io
import json
import logging
import threading
import time
from concurrent import futures
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import grpc
import torch
from PIL import Image

from batchflow.clients.coordinator_client import CoordinatorGrpcClient
from batchflow.common.s3io import read_s3_bytes
from batchflow.common.transforms import build_image_transform
from batchflow.proto import batchflow_pb2
from batchflow.proto import batchflow_pb2_grpc


LOGGER = logging.getLogger("batchflow.worker.grpc")


@dataclass(frozen=True)
class MaterializedPayload:
    payload: bytes
    payload_format: str


@dataclass
class StoredPayload:
    payload: bytes
    expires_at_ms: int = 0


class InMemoryPayloadStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._payloads: dict[tuple[int, str], StoredPayload] = {}

    def put(
        self,
        *,
        key: str,
        storage_class: int,
        payload: bytes,
        ttl_seconds: float | None = None,
    ) -> int:
        expires_at_ms = 0

        if ttl_seconds is not None and ttl_seconds > 0:
            expires_at_ms = int((time.time() + ttl_seconds) * 1000)

        with self._lock:
            self._payloads[(storage_class, key)] = StoredPayload(
                payload=payload,
                expires_at_ms=expires_at_ms,
            )

        return expires_at_ms

    def get(
        self,
        *,
        key: str,
        storage_class: int,
    ) -> bytes | None:
        now_ms = int(time.time() * 1000)

        with self._lock:
            item = self._payloads.get((storage_class, key))

            if item is None:
                return None

            if item.expires_at_ms and item.expires_at_ms <= now_ms:
                del self._payloads[(storage_class, key)]
                return None

            return item.payload

    def cleanup_expired(self) -> None:
        now_ms = int(time.time() * 1000)

        with self._lock:
            expired_keys = [
                key
                for key, item in self._payloads.items()
                if item.expires_at_ms and item.expires_at_ms <= now_ms
            ]

            for key in expired_keys:
                del self._payloads[key]


class WorkerDataService(batchflow_pb2_grpc.WorkerDataServiceServicer):
    def __init__(self, payload_store: InMemoryPayloadStore) -> None:
        self.payload_store = payload_store

    def FetchBatch(self, request, context):
        payload = self.payload_store.get(
            key=request.key,
            storage_class=request.storage_class,
        )

        if payload is None:
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"batch not found: key={request.key} "
                f"storage_class={request.storage_class}",
            )

        return batchflow_pb2.FetchBatchResponse(
            key=request.key,
            storage_class=request.storage_class,
            payload=payload,
        )


class DataWorker:
    def __init__(
        self,
        *,
        worker_id: str,
        coordinator_address: str,
        hostname: str,
        fetch_host: str,
        fetch_port: int,
        poll_interval_seconds: float,
        heartbeat_interval_seconds: float,
        s3_fetch_threads: int,
        decode_threads: int,
        transient_ttl: int,
    ) -> None:
        
        self.worker_id = worker_id
        self.coordinator_address = coordinator_address
        self.hostname = hostname
        self.fetch_host = fetch_host
        self.fetch_port = fetch_port
        self.poll_interval_seconds = poll_interval_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.s3_fetch_threads = s3_fetch_threads
        self.decode_threads = decode_threads
        self.transient_ttl = transient_ttl
        self.coordinator_client = CoordinatorGrpcClient(coordinator_address)
        self.payload_store = InMemoryPayloadStore()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_heartbeat = 0.0
        self._data_server: grpc.Server | None = None
        self.s3_client = None

    def start(self) -> None:
        grpc_thread_pool_size = 8

        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=grpc_thread_pool_size),
            options=[
                ("grpc.max_send_message_length", 256 * 1024 * 1024),
                ("grpc.max_receive_message_length", 256 * 1024 * 1024),
            ],
        )

        batchflow_pb2_grpc.add_WorkerDataServiceServicer_to_server(
            WorkerDataService(self.payload_store),
            server,
        )

        bind_addr = f"{self.fetch_host}:{self.fetch_port}"
        server.add_insecure_port(bind_addr)
        server.start()
        self._data_server = server

        self.coordinator_client.connect()

        self.coordinator_client.register_worker(
            worker_id=self.worker_id,
            hostname=self.hostname,
            metadata={
                "fetch_host": self.fetch_host,
                "fetch_port": str(self.fetch_port),
                "s3_fetch_threads": str(self.s3_fetch_threads),
                "decode_threads": str(self.decode_threads),
            },
        )

        self._thread = threading.Thread(
            target=self._run_loop,
            name=self.worker_id,
            daemon=True,
        )
        self._thread.start()

        LOGGER.info(
            "grpc worker started worker_id=%s fetch_addr=%s",
            self.worker_id,
            bind_addr,
        )

    def stop(self) -> None:
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=5.0)

        if self._data_server is not None:
            self._data_server.stop(0)

        self.coordinator_client.close()

        LOGGER.info("grpc worker stopped worker_id=%s", self.worker_id)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            task_id: str | None = None

            try:
                self._maybe_heartbeat()

                resp = self.coordinator_client.poll_materialization_task(
                    self.worker_id,
                )

                if not resp.has_task:
                    time.sleep(self.poll_interval_seconds)
                    continue

                task = resp.task
                spec = task.batch_spec
                task_id = task.task_id

                materialized = self._materialize_payload(spec)
                payload = materialized.payload
                payload_format = materialized.payload_format

                if task.storage_class == batchflow_pb2.STORAGE_CLASS_REUSABLE:
                    fetch_key = spec.cache_key
                    expires_at_ms = self.payload_store.put(
                        key=fetch_key,
                        storage_class=batchflow_pb2.STORAGE_CLASS_REUSABLE,
                        payload=payload,
                    )

                elif task.storage_class == batchflow_pb2.STORAGE_CLASS_TRANSIENT:
                    fetch_key = spec.batch_id
                    expires_at_ms = self.payload_store.put(
                        key=fetch_key,
                        storage_class=batchflow_pb2.STORAGE_CLASS_TRANSIENT,
                        payload=payload,
                        ttl_seconds=self.transient_ttl,
                    )

                else:
                    raise ValueError(f"unknown storage_class={task.storage_class}")

                self.coordinator_client.complete_materialization_task(
                    task_id=task.task_id,
                    worker_id=self.worker_id,
                    location=f"grpc://{self.fetch_host}:{self.fetch_port}",
                    size_bytes=len(payload),
                    storage_class=task.storage_class,
                    expires_at_ms=expires_at_ms,
                    metadata={
                        "fetch_host": self.fetch_host,
                        "fetch_port": str(self.fetch_port),
                        "fetch_key": fetch_key,
                        "payload_format": payload_format,
                    },
                )

                self.payload_store.cleanup_expired()

            except Exception as exc:
                LOGGER.exception(
                    "worker_id=%s failed in loop: %s",
                    self.worker_id,
                    exc,
                )

                if task_id is not None:
                    try:
                        self.coordinator_client.fail_materialization_task(
                            task_id=task_id,
                            worker_id=self.worker_id,
                            reason=str(exc),
                        )
                    except Exception:
                        LOGGER.exception(
                            "worker_id=%s failed to report task failure",
                            self.worker_id,
                        )

                time.sleep(self.poll_interval_seconds)

    def _maybe_heartbeat(self) -> None:
        now = time.time()

        if now - self._last_heartbeat >= self.heartbeat_interval_seconds:
            self.coordinator_client.heartbeat_worker(self.worker_id)
            self._last_heartbeat = now

    def _materialize_payload(
        self,
        spec: batchflow_pb2.BatchSpec,
    ) -> MaterializedPayload:


        sample_metas = [
            _proto_kv_to_dict(sample.metadata)
            for sample in spec.ordered_samples
        ]

        if _is_s3_image_batch(spec, sample_metas):
            return MaterializedPayload(
                payload=self._materialize_image_batch_binary(spec, sample_metas),
                payload_format="torch_image_batch_v1",
            )

        if _is_memory_synthetic_batch(spec):
            return MaterializedPayload(
                payload=self._materialize_synthetic_json_batch(spec),
                payload_format="json_synthetic_batch_v1",
            )

        sample_uris = [
            sample.source_uri
            for sample in spec.ordered_samples[:3]
        ]

        raise NotImplementedError(
            "unsupported batch type; expected S3 image batch or memory synthetic batch. "
            f"sample_uris={sample_uris}"
        )

    def _fetch_one_sample(
        self,
        sample: batchflow_pb2.SampleRef,
    ) -> tuple[batchflow_pb2.SampleRef, bytes, float]:
        io_start = time.perf_counter()
        raw = read_s3_bytes(sample.source_uri, s3_client=self.s3_client)
        worker_io_time_sec = time.perf_counter() - io_start

        return sample, raw, worker_io_time_sec

    def _decode_transform_one_sample(
        self,
        item: tuple[int, batchflow_pb2.SampleRef, bytes, float],
        *,
        sample_meta_by_id: dict[str, dict[str, str]],
        transform,
    ) -> tuple[int, dict[str, Any]]:
        idx, sample, raw, worker_io_time_sec = item
        sample_meta = sample_meta_by_id[sample.sample_id]

        decode_start = time.perf_counter()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        worker_decode_time_sec = time.perf_counter() - decode_start

        transform_start = time.perf_counter()
        image_tensor = transform(image)
        worker_transform_time_sec = time.perf_counter() - transform_start

        return idx, {
            "image_tensor": image_tensor,
            "label": int(sample_meta["label"]),
            "sample_id": sample.sample_id,
            "class_name": sample_meta.get("class_name", ""),
            "source_uri": sample.source_uri,
            "worker_io_time_sec": worker_io_time_sec,
            "worker_decode_time_sec": worker_decode_time_sec,
            "worker_transform_time_sec": worker_transform_time_sec,
        }

    def _materialize_image_batch_binary(
        self,
        spec: batchflow_pb2.BatchSpec,
        sample_metas: list[dict[str, str]],
    ) -> bytes:
        transform_name = sample_metas[0].get("transform")
        transform = build_image_transform(transform_name)

        if self.s3_fetch_threads <= 1:
            fetched = [
                self._fetch_one_sample(sample)
                for sample in spec.ordered_samples
            ]
        else:
            with ThreadPoolExecutor(max_workers=self.s3_fetch_threads) as executor:
                fetched = list(
                    executor.map(self._fetch_one_sample, spec.ordered_samples)
                )

        sample_meta_by_id = {
            sample.sample_id: meta
            for sample, meta in zip(spec.ordered_samples, sample_metas)
        }

        indexed_fetched = [
            (idx, sample, raw, worker_io_time_sec)
            for idx, (sample, raw, worker_io_time_sec) in enumerate(fetched)
        ]

        if self.decode_threads <= 1:
            decoded_transformed = [
                self._decode_transform_one_sample(
                    item,
                    sample_meta_by_id=sample_meta_by_id,
                    transform=transform,
                )
                for item in indexed_fetched
            ]
        else:
            with ThreadPoolExecutor(max_workers=self.decode_threads) as executor:
                decoded_transformed = list(
                    executor.map(
                        lambda item: self._decode_transform_one_sample(
                            item,
                            sample_meta_by_id=sample_meta_by_id,
                            transform=transform,
                        ),
                        indexed_fetched,
                    )
                )

        decoded_transformed.sort(key=lambda item: item[0])

        images: list[torch.Tensor] = []
        labels: list[int] = []
        sample_ids: list[str] = []
        class_names: list[str] = []
        source_uris: list[str] = []
        worker_io_times: list[float] = []
        worker_decode_times: list[float] = []
        worker_transform_times: list[float] = []

        for _, result in decoded_transformed:
            images.append(result["image_tensor"])
            labels.append(result["label"])
            sample_ids.append(result["sample_id"])
            class_names.append(result["class_name"])
            source_uris.append(result["source_uri"])
            worker_io_times.append(result["worker_io_time_sec"])
            worker_decode_times.append(result["worker_decode_time_sec"])
            worker_transform_times.append(result["worker_transform_time_sec"])

        stack_start = time.perf_counter()
        image_batch = torch.stack(images, dim=0)
        label_batch = torch.tensor(labels, dtype=torch.long)
        worker_stack_time_sec = time.perf_counter() - stack_start

        batch_payload = {
            "image": image_batch,
            "label": label_batch,
            "sample_id": sample_ids,
            "class_name": class_names,
            "source_uri": source_uris,
            "worker_io_time_sec": torch.tensor(worker_io_times, dtype=torch.float32),
            "worker_decode_time_sec": torch.tensor(
                worker_decode_times,
                dtype=torch.float32,
            ),
            "worker_transform_time_sec": torch.tensor(
                worker_transform_times,
                dtype=torch.float32,
            ),
            "worker_stack_time_sec": float(worker_stack_time_sec),
            "worker_serialize_time_sec": 0.0,
            "batch_size": len(images),
            "batch_id": spec.batch_id,
            "batch_index": int(spec.batch_index),
            "job_id": spec.job_id,
            "epoch": int(spec.epoch),
            "rank": int(spec.rank),
        }

        serialize_start = time.perf_counter()
        buf = io.BytesIO()
        torch.save(batch_payload, buf)
        worker_serialize_time_sec = time.perf_counter() - serialize_start

        batch_payload["worker_serialize_time_sec"] = float(worker_serialize_time_sec)

        buf = io.BytesIO()
        torch.save(batch_payload, buf)
        return buf.getvalue()

    def _materialize_synthetic_json_batch(
        self,
        spec: batchflow_pb2.BatchSpec,
    ) -> bytes:
        rows: list[dict[str, Any]] = []

        for sample in spec.ordered_samples:
            x = _synthetic_sample_index(sample.source_uri)

            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "source_uri": sample.source_uri,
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

        return json.dumps(rows, separators=(",", ":")).encode("utf-8")


def _proto_kv_to_dict(items) -> dict[str, str]:
    return {kv.key: kv.value for kv in items}


def _is_s3_image_batch(
    spec: batchflow_pb2.BatchSpec,
    sample_metas: list[dict[str, str]],
) -> bool:
    return all(
        str(sample.source_uri).startswith("s3://") and meta.get("format") == "image"
        for sample, meta in zip(spec.ordered_samples, sample_metas)
    )


def _is_memory_synthetic_batch(spec: batchflow_pb2.BatchSpec) -> bool:
    return all(
        str(sample.source_uri).startswith("memory://synthetic")
        for sample in spec.ordered_samples
    )


def _synthetic_sample_index(source_uri: str) -> int:
    try:
        return int(source_uri.rsplit("/", 1)[-1].split("-")[-1])
    except ValueError as exc:
        raise ValueError(f"invalid synthetic sample URI: {source_uri}") from exc