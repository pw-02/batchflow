from __future__ import annotations

import asyncio
import json
import logging
import socket
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import grpc
from batchflow.dispatcher.store import DispatcherStore, WorkerBatchPublisher
from batchflow.generated import batchflow_pb2_grpc, batchflow_pb2

LOGGER = logging.getLogger("batchflow.worker")


@dataclass
class WorkerConfig:
    worker_id: str
    dispatcher_addr: str = "localhost:50051"
    hostname: str = socket.gethostname()
    zone: str = "dev"
    version: str = "v1"
    capabilities: Optional[List[str]] = None

    max_leases: int = 1
    heartbeat_interval_seconds: float = 3.0
    lease_renew_interval_seconds: float = 5.0
    poll_interval_seconds: float = 1.0

    batch_size: int = 4
    simulated_records_per_shard: int = 20
    per_record_delay_seconds: float = 0.02


class FakeShardReader:
    """
    Placeholder reader for the current design.
    Later replace with parquet/jsonl/webdataset/etc.
    """

    def __init__(self, records_per_shard: int, per_record_delay_seconds: float = 0.0) -> None:
        self.records_per_shard = records_per_shard
        self.per_record_delay_seconds = per_record_delay_seconds

    async def read_records(self, shard_id: str, start_offset: int = 0):
        try:
            shard_num = int(shard_id.split("-")[-1])
        except Exception:
            shard_num = 0

        for i in range(start_offset, self.records_per_shard):
            if self.per_record_delay_seconds > 0:
                await asyncio.sleep(self.per_record_delay_seconds)
            yield {
                "sample_id": f"{shard_id}:{i}",
                "x": shard_num * 1000 + i,
                "label": (shard_num + i) % 3,
            }


def apply_transform(record: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(record)
    out["x2"] = out["x"] * 2
    return out


def encode_batch_payload(records: List[Dict[str, Any]]) -> bytes:
    return json.dumps(records, separators=(",", ":")).encode("utf-8")


class DispatcherClient:
    def __init__(self, dispatcher_addr: str) -> None:
        self.dispatcher_addr = dispatcher_addr
        self.channel: Optional[grpc.aio.Channel] = None
        self.stub: Optional[batchflow_pb2_grpc.DataServiceStub] = None

    async def connect(self) -> None:
        self.channel = grpc.aio.insecure_channel(
            self.dispatcher_addr,
            options=[
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ],
        )
        self.stub = batchflow_pb2_grpc.DataServiceStub(self.channel)

    async def close(self) -> None:
        if self.channel is not None:
            await self.channel.close()

    async def register_worker(self, config: WorkerConfig) -> batchflow_pb2.RegisterWorkerResponse:
        assert self.stub is not None
        return await self.stub.RegisterWorker(
            batchflow_pb2.RegisterWorkerRequest(
                info=batchflow_pb2.WorkerInfo(
                    worker_id=config.worker_id,
                    hostname=config.hostname,
                    zone=config.zone,
                    version=config.version,
                    capabilities=list(config.capabilities or []),
                )
            )
        )

    async def heartbeat(
        self,
        worker_id: str,
        active_lease_ids: List[str],
    ) -> batchflow_pb2.HeartbeatWorkerResponse:
        assert self.stub is not None
        return await self.stub.HeartbeatWorker(
            batchflow_pb2.HeartbeatWorkerRequest(
                worker_id=worker_id,
                active_lease_ids=active_lease_ids,
                inflight_batches=0,
            )
        )

    async def acquire_shard_lease(
        self,
        worker_id: str,
        max_leases: int,
    ) -> batchflow_pb2.AcquireShardLeaseResponse:
        assert self.stub is not None
        return await self.stub.AcquireShardLease(
            batchflow_pb2.AcquireShardLeaseRequest(
                worker_id=worker_id,
                max_leases=max_leases,
            )
        )

    async def renew_shard_lease(
        self,
        worker_id: str,
        lease_id: str,
        cursor: batchflow_pb2.Cursor,
    ) -> batchflow_pb2.RenewShardLeaseResponse:
        assert self.stub is not None
        return await self.stub.RenewShardLease(
            batchflow_pb2.RenewShardLeaseRequest(
                worker_id=worker_id,
                lease_id=lease_id,
                cursor=cursor,
            )
        )

    async def complete_shard_lease(
        self,
        worker_id: str,
        lease_id: str,
        final_cursor: batchflow_pb2.Cursor,
        produced_batches: int,
        produced_records: int,
    ) -> batchflow_pb2.CompleteShardLeaseResponse:
        assert self.stub is not None
        return await self.stub.CompleteShardLease(
            batchflow_pb2.CompleteShardLeaseRequest(
                worker_id=worker_id,
                lease_id=lease_id,
                final_cursor=final_cursor,
                produced_batches=produced_batches,
                produced_records=produced_records,
            )
        )

    async def fail_shard_lease(
        self,
        worker_id: str,
        lease_id: str,
        reason: str,
        retryable: bool,
        last_cursor: Optional[batchflow_pb2.Cursor] = None,
    ) -> batchflow_pb2.FailShardLeaseResponse:
        assert self.stub is not None
        req = batchflow_pb2.FailShardLeaseRequest(
            worker_id=worker_id,
            lease_id=lease_id,
            reason=reason,
            retryable=retryable,
        )
        if last_cursor is not None:
            req.last_cursor.CopyFrom(last_cursor)
        return await self.stub.FailShardLease(req)


class WorkerRuntime:
    def __init__(
        self,
        config: WorkerConfig,
        dispatcher_client: DispatcherClient,
        batch_publisher: WorkerBatchPublisher,
        shard_reader: FakeShardReader,
    ) -> None:
        self.config = config
        self.dispatcher_client = dispatcher_client
        self.batch_publisher = batch_publisher
        self.shard_reader = shard_reader

        self._stop = asyncio.Event()
        self._active_lease_ids: set[str] = set()
        self._lease_tasks: Dict[str, asyncio.Task[None]] = {}
        self._heartbeat_task: Optional[asyncio.Task[None]] = None

    async def start(self) -> None:
        await self.dispatcher_client.connect()
        await self.dispatcher_client.register_worker(self.config)
        LOGGER.info("registered worker_id=%s", self.config.worker_id)
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def stop(self) -> None:
        self._stop.set()

        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass

        for task in list(self._lease_tasks.values()):
            task.cancel()
        for task in list(self._lease_tasks.values()):
            try:
                await task
            except asyncio.CancelledError:
                pass

        await self.dispatcher_client.close()

    async def run_forever(self) -> None:
        await self.start()
        try:
            while not self._stop.is_set():
                available_slots = self.config.max_leases - len(self._lease_tasks)
                if available_slots <= 0:
                    await asyncio.sleep(self.config.poll_interval_seconds)
                    continue

                resp = await self.dispatcher_client.acquire_shard_lease(
                    worker_id=self.config.worker_id,
                    max_leases=available_slots,
                )

                if not resp.leases:
                    await asyncio.sleep(self.config.poll_interval_seconds)
                    continue

                for lease in resp.leases:
                    if lease.lease_id in self._lease_tasks:
                        continue
                    self._active_lease_ids.add(lease.lease_id)
                    LOGGER.info(
                        "acquired lease_id=%s session_id=%s shard_id=%s rank=%s",
                        lease.lease_id,
                        lease.session_id,
                        lease.assignment.shard_id,
                        lease.assignment.rank,
                    )
                    task = asyncio.create_task(self._process_lease(lease))
                    self._lease_tasks[lease.lease_id] = task
                    task.add_done_callback(lambda _t, lid=lease.lease_id: self._on_lease_done(lid))
        finally:
            await self.stop()

    def _on_lease_done(self, lease_id: str) -> None:
        self._lease_tasks.pop(lease_id, None)
        self._active_lease_ids.discard(lease_id)

    async def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self.dispatcher_client.heartbeat(
                    worker_id=self.config.worker_id,
                    active_lease_ids=sorted(self._active_lease_ids),
                )
            except Exception:
                LOGGER.exception("heartbeat failed")
            await asyncio.sleep(self.config.heartbeat_interval_seconds)

    async def _process_lease(self, lease: batchflow_pb2.ShardLease) -> None:
        renew_task: Optional[asyncio.Task[None]] = None

        current_cursor = batchflow_pb2.Cursor(
            session_id=lease.session_id,
            epoch=0,
            rank=lease.assignment.rank,
            current_lease_id=lease.lease_id,
            current_shard_id=lease.assignment.shard_id,
            shard_record_offset=lease.start_record_offset,
            attempt=lease.attempt,
        )

        produced_batches = 0
        produced_records = 0
        last_batch_index = -1
        last_batch_id = ""

        try:
            renew_task = asyncio.create_task(self._renew_loop(lease, current_cursor))

            batch: List[Dict[str, Any]] = []
            batch_start_offset = int(lease.start_record_offset)
            current_offset = int(lease.start_record_offset)

            async for record in self.shard_reader.read_records(
                shard_id=lease.assignment.shard_id,
                start_offset=int(lease.start_record_offset),
            ):
                transformed = apply_transform(record)
                batch.append(transformed)
                current_offset += 1
                current_cursor.shard_record_offset = current_offset

                if len(batch) >= self.config.batch_size:
                    payload = encode_batch_payload(batch)
                    batch_state = await self.batch_publisher.publish_batch(
                        session_id=lease.session_id,
                        lease_id=lease.lease_id,
                        shard_id=lease.assignment.shard_id,
                        attempt=lease.attempt,
                        payload=payload,
                        record_count=len(batch),
                        source_start=batch_start_offset,
                        source_end_exclusive=current_offset,
                        is_last_batch_for_lease=False,
                        payload_format=batchflow_pb2.PAYLOAD_FORMAT_JSONL,
                    )
                    produced_batches += 1
                    produced_records += len(batch)
                    last_batch_index = batch_state.batch_index
                    last_batch_id = batch_state.batch_id

                    LOGGER.info(
                        "published batch lease_id=%s batch_index=%s shard_id=%s records=%s",
                        lease.lease_id,
                        batch_state.batch_index,
                        lease.assignment.shard_id,
                        len(batch),
                    )

                    batch = []
                    batch_start_offset = current_offset

            if batch:
                payload = encode_batch_payload(batch)
                batch_state = await self.batch_publisher.publish_batch(
                    session_id=lease.session_id,
                    lease_id=lease.lease_id,
                    shard_id=lease.assignment.shard_id,
                    attempt=lease.attempt,
                    payload=payload,
                    record_count=len(batch),
                    source_start=batch_start_offset,
                    source_end_exclusive=current_offset,
                    is_last_batch_for_lease=True,
                    payload_format=batchflow_pb2.PAYLOAD_FORMAT_JSONL,
                )
                produced_batches += 1
                produced_records += len(batch)
                last_batch_index = batch_state.batch_index
                last_batch_id = batch_state.batch_id

                LOGGER.info(
                    "published final batch lease_id=%s batch_index=%s shard_id=%s records=%s",
                    lease.lease_id,
                    batch_state.batch_index,
                    lease.assignment.shard_id,
                    len(batch),
                )

            if last_batch_index >= 0:
                current_cursor.last_committed_batch_index = last_batch_index
                current_cursor.last_committed_batch_id = last_batch_id
            current_cursor.updated_at.GetCurrentTime()

            await self.dispatcher_client.complete_shard_lease(
                worker_id=self.config.worker_id,
                lease_id=lease.lease_id,
                final_cursor=current_cursor,
                produced_batches=produced_batches,
                produced_records=produced_records,
            )

            LOGGER.info(
                "completed lease_id=%s session_id=%s shard_id=%s batches=%d records=%d",
                lease.lease_id,
                lease.session_id,
                lease.assignment.shard_id,
                produced_batches,
                produced_records,
            )

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.exception(
                "failed processing lease_id=%s session_id=%s shard_id=%s",
                lease.lease_id,
                lease.session_id,
                lease.assignment.shard_id,
            )
            try:
                await self.dispatcher_client.fail_shard_lease(
                    worker_id=self.config.worker_id,
                    lease_id=lease.lease_id,
                    reason=str(exc),
                    retryable=True,
                    last_cursor=current_cursor,
                )
            except Exception:
                LOGGER.exception("failed reporting lease failure")
        finally:
            if renew_task is not None:
                renew_task.cancel()
                try:
                    await renew_task
                except asyncio.CancelledError:
                    pass

    async def _renew_loop(
        self,
        lease: batchflow_pb2.ShardLease,
        current_cursor: batchflow_pb2.Cursor,
    ) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(self.config.lease_renew_interval_seconds)
            try:
                current_cursor.updated_at.GetCurrentTime()
                await self.dispatcher_client.renew_shard_lease(
                    worker_id=self.config.worker_id,
                    lease_id=lease.lease_id,
                    cursor=current_cursor,
                )
                LOGGER.debug("renewed lease_id=%s", lease.lease_id)
            except Exception:
                LOGGER.exception("failed renewing lease_id=%s", lease.lease_id)


async def run_worker_with_local_store(
    store: DispatcherStore,
    dispatcher_addr: str = "localhost:50051",
) -> None:
    logging.basicConfig(level=logging.INFO)

    config = WorkerConfig(
        worker_id=f"worker-{uuid.uuid4().hex[:8]}",
        dispatcher_addr=dispatcher_addr,
        capabilities=["jsonl", "cpu"],
    )
    dispatcher_client = DispatcherClient(dispatcher_addr=dispatcher_addr)
    batch_publisher = WorkerBatchPublisher(store=store)
    shard_reader = FakeShardReader(
        records_per_shard=config.simulated_records_per_shard,
        per_record_delay_seconds=config.per_record_delay_seconds,
    )

    runtime = WorkerRuntime(
        config=config,
        dispatcher_client=dispatcher_client,
        batch_publisher=batch_publisher,
        shard_reader=shard_reader,
    )
    await runtime.run_forever()


if __name__ == "__main__":
    raise SystemExit(
        "Use this module from batchflow.dev.bootstrap so the worker and dispatcher "
        "share the same DispatcherStore in the current design."
    )