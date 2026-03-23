from __future__ import annotations

import asyncio
import dataclasses
import time
import uuid
from typing import Dict, List, Optional

from google.protobuf import timestamp_pb2

from batchflow.generated import batchflow_pb2


def now_ts() -> timestamp_pb2.Timestamp:
    ts = timestamp_pb2.Timestamp()
    ts.FromMilliseconds(int(time.time() * 1000))
    return ts


def unix_ms_now() -> int:
    return int(time.time() * 1000)


def make_session_id() -> str:
    return str(uuid.uuid4())


def make_lease_id() -> str:
    return str(uuid.uuid4())


def make_batch_id() -> str:
    return str(uuid.uuid4())


def timestamp_from_ms(ms: int) -> timestamp_pb2.Timestamp:
    ts = timestamp_pb2.Timestamp()
    ts.FromMilliseconds(ms)
    return ts


@dataclasses.dataclass
class DatasetState:
    dataset_id: str
    dataset_version: str
    shard_ids: List[str]
    raw: batchflow_pb2.DatasetDescriptor


@dataclasses.dataclass
class PipelineState:
    pipeline_id: str
    pipeline_version: str
    raw: batchflow_pb2.PipelineDescriptor


@dataclasses.dataclass
class SessionState:
    session_id: str
    spec: batchflow_pb2.SessionSpec
    status: int
    created_at_ms: int
    updated_at_ms: int
    cursor: batchflow_pb2.Cursor
    next_stream_batch_index: int = 0
    assigned_shards: List[str] = dataclasses.field(default_factory=list)
    completed_shards: set[str] = dataclasses.field(default_factory=set)
    closed_reason: str = ""


@dataclasses.dataclass
class WorkerState:
    worker_id: str
    info: batchflow_pb2.WorkerInfo
    status: int
    registered_at_ms: int
    last_heartbeat_at_ms: int
    active_lease_ids: set[str] = dataclasses.field(default_factory=set)


@dataclasses.dataclass
class LeaseState:
    lease_id: str
    session_id: str
    worker_id: str
    shard_id: str
    rank: int
    attempt: int
    leased_at_ms: int
    expires_at_ms: int
    status: int
    start_record_offset: int = 0


@dataclasses.dataclass
class BatchState:
    batch_id: str
    session_id: str
    epoch: int
    rank: int
    batch_index: int
    lease_id: str
    shard_id: str
    attempt: int
    payload_format: int
    payload: bytes
    record_count: int
    source_start: int
    source_end_exclusive: int
    is_last_batch_for_lease: bool
    emitted_at_ms: int


class DispatcherStore:
    def __init__(self, lease_ttl_seconds: int = 30) -> None:
        self._datasets: Dict[tuple[str, str], DatasetState] = {}
        self._pipelines: Dict[tuple[str, str], PipelineState] = {}
        self._sessions: Dict[str, SessionState] = {}
        self._workers: Dict[str, WorkerState] = {}
        self._leases: Dict[str, LeaseState] = {}
        self._batches_by_session: Dict[str, List[BatchState]] = {}
        self._lease_ttl_ms = lease_ttl_seconds * 1000
        self._lock = asyncio.Lock()

    async def register_dataset(self, desc: batchflow_pb2.DatasetDescriptor) -> DatasetState:
        async with self._lock:
            key = (desc.ref.dataset_id, desc.ref.dataset_version)
            shard_count = int(desc.shard_count)
            shard_ids = [f"shard-{i}" for i in range(shard_count)]
            state = DatasetState(
                dataset_id=desc.ref.dataset_id,
                dataset_version=desc.ref.dataset_version,
                shard_ids=shard_ids,
                raw=desc,
            )
            self._datasets[key] = state
            return state

    async def get_dataset(self, dataset_id: str, dataset_version: str) -> DatasetState:
        async with self._lock:
            key = (dataset_id, dataset_version)
            if key not in self._datasets:
                raise KeyError(f"unknown dataset {dataset_id}:{dataset_version}")
            return self._datasets[key]

    async def register_pipeline(self, desc: batchflow_pb2.PipelineDescriptor) -> PipelineState:
        async with self._lock:
            key = (desc.ref.pipeline_id, desc.ref.pipeline_version)
            state = PipelineState(
                pipeline_id=desc.ref.pipeline_id,
                pipeline_version=desc.ref.pipeline_version,
                raw=desc,
            )
            self._pipelines[key] = state
            return state

    async def get_pipeline(self, pipeline_id: str, pipeline_version: str) -> PipelineState:
        async with self._lock:
            key = (pipeline_id, pipeline_version)
            if key not in self._pipelines:
                raise KeyError(f"unknown pipeline {pipeline_id}:{pipeline_version}")
            return self._pipelines[key]

    async def open_session(self, spec: batchflow_pb2.SessionSpec) -> SessionState:
        dataset = await self.get_dataset(spec.dataset.dataset_id, spec.dataset.dataset_version)
        await self.get_pipeline(spec.pipeline.pipeline_id, spec.pipeline.pipeline_version)

        async with self._lock:
            session_id = make_session_id()
            assigned_shards = dataset.shard_ids[spec.rank :: spec.world_size]

            cursor = batchflow_pb2.Cursor(
                session_id=session_id,
                epoch=spec.epoch,
                rank=spec.rank,
                last_committed_batch_index=0,
                last_committed_batch_id="",
                current_lease_id="",
                current_shard_id="",
                shard_record_offset=0,
                attempt=0,
                updated_at=now_ts(),
            )

            state = SessionState(
                session_id=session_id,
                spec=spec,
                status=batchflow_pb2.SESSION_STATUS_OPEN,
                created_at_ms=unix_ms_now(),
                updated_at_ms=unix_ms_now(),
                cursor=cursor,
                assigned_shards=assigned_shards,
            )
            self._sessions[session_id] = state
            self._batches_by_session[session_id] = []
            return state

    async def get_session(self, session_id: str) -> SessionState:
        async with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"unknown session {session_id}")
            return self._sessions[session_id]

    async def checkpoint_session(self, session_id: str, cursor: batchflow_pb2.Cursor) -> SessionState:
        async with self._lock:
            session = self._sessions[session_id]
            session.cursor.CopyFrom(cursor)
            session.cursor.updated_at.CopyFrom(now_ts())
            session.updated_at_ms = unix_ms_now()
            return session

    async def close_session(self, session_id: str, reason: str) -> SessionState:
        async with self._lock:
            session = self._sessions[session_id]
            session.status = batchflow_pb2.SESSION_STATUS_CLOSED
            session.closed_reason = reason
            session.updated_at_ms = unix_ms_now()
            return session

    async def register_worker(self, info: batchflow_pb2.WorkerInfo) -> WorkerState:
        async with self._lock:
            state = WorkerState(
                worker_id=info.worker_id,
                info=info,
                status=batchflow_pb2.WORKER_STATUS_REGISTERED,
                registered_at_ms=unix_ms_now(),
                last_heartbeat_at_ms=unix_ms_now(),
            )
            self._workers[info.worker_id] = state
            return state

    async def heartbeat_worker(self, worker_id: str, active_lease_ids: List[str]) -> WorkerState:
        async with self._lock:
            worker = self._workers[worker_id]
            worker.status = batchflow_pb2.WORKER_STATUS_ACTIVE
            worker.last_heartbeat_at_ms = unix_ms_now()
            worker.active_lease_ids = set(active_lease_ids)
            return worker

    async def _expire_dead_leases_locked(self) -> None:
        now = unix_ms_now()
        for lease in self._leases.values():
            if lease.status in (
                batchflow_pb2.LEASE_STATUS_COMPLETED,
                batchflow_pb2.LEASE_STATUS_FAILED,
                batchflow_pb2.LEASE_STATUS_EXPIRED,
            ):
                continue
            if lease.expires_at_ms < now:
                lease.status = batchflow_pb2.LEASE_STATUS_EXPIRED
                worker = self._workers.get(lease.worker_id)
                if worker is not None:
                    worker.active_lease_ids.discard(lease.lease_id)

    async def acquire_shard_leases(
        self,
        worker_id: str,
        max_leases: int,
        session_ids: Optional[List[str]] = None,
    ) -> List[LeaseState]:
        async with self._lock:
            await self._expire_dead_leases_locked()

            worker = self._workers[worker_id]
            sessions = list(self._sessions.values())
            if session_ids:
                allowed = set(session_ids)
                sessions = [s for s in sessions if s.session_id in allowed]

            acquired: List[LeaseState] = []
            for session in sessions:
                if len(acquired) >= max_leases:
                    break
                if session.status in (
                    batchflow_pb2.SESSION_STATUS_CLOSED,
                    batchflow_pb2.SESSION_STATUS_COMPLETED,
                    batchflow_pb2.SESSION_STATUS_FAILED,
                ):
                    continue

                leased_shards = {
                    lease.shard_id
                    for lease in self._leases.values()
                    if lease.session_id == session.session_id
                    and lease.status in (
                        batchflow_pb2.LEASE_STATUS_ACQUIRED,
                        batchflow_pb2.LEASE_STATUS_RENEWED,
                    )
                }

                for shard_id in session.assigned_shards:
                    if len(acquired) >= max_leases:
                        break
                    if shard_id in session.completed_shards or shard_id in leased_shards:
                        continue

                    lease = LeaseState(
                        lease_id=make_lease_id(),
                        session_id=session.session_id,
                        worker_id=worker_id,
                        shard_id=shard_id,
                        rank=session.spec.rank,
                        attempt=1,
                        leased_at_ms=unix_ms_now(),
                        expires_at_ms=unix_ms_now() + self._lease_ttl_ms,
                        status=batchflow_pb2.LEASE_STATUS_ACQUIRED,
                    )
                    self._leases[lease.lease_id] = lease
                    worker.active_lease_ids.add(lease.lease_id)
                    acquired.append(lease)

            return acquired

    async def renew_shard_lease(
        self,
        worker_id: str,
        lease_id: str,
        cursor: Optional[batchflow_pb2.Cursor],
    ) -> LeaseState:
        async with self._lock:
            lease = self._leases[lease_id]
            if lease.worker_id != worker_id:
                raise PermissionError(
                    f"lease {lease_id} belongs to {lease.worker_id}, not {worker_id}"
                )
            if lease.status not in (
                batchflow_pb2.LEASE_STATUS_ACQUIRED,
                batchflow_pb2.LEASE_STATUS_RENEWED,
            ):
                raise ValueError(f"lease {lease_id} is not renewable in state={lease.status}")

            lease.expires_at_ms = unix_ms_now() + self._lease_ttl_ms
            lease.status = batchflow_pb2.LEASE_STATUS_RENEWED

            if cursor is not None:
                session = self._sessions[lease.session_id]
                session.cursor.CopyFrom(cursor)
                session.cursor.updated_at.CopyFrom(now_ts())
                session.updated_at_ms = unix_ms_now()

            return lease

    async def complete_shard_lease(
        self,
        worker_id: str,
        lease_id: str,
        final_cursor: batchflow_pb2.Cursor,
    ) -> LeaseState:
        async with self._lock:
            lease = self._leases[lease_id]
            if lease.worker_id != worker_id:
                raise PermissionError(
                    f"lease {lease_id} belongs to {lease.worker_id}, not {worker_id}"
                )

            lease.status = batchflow_pb2.LEASE_STATUS_COMPLETED
            lease.expires_at_ms = unix_ms_now()

            session = self._sessions[lease.session_id]
            session.completed_shards.add(lease.shard_id)
            session.cursor.CopyFrom(final_cursor)
            session.cursor.updated_at.CopyFrom(now_ts())
            session.updated_at_ms = unix_ms_now()

            self._workers[worker_id].active_lease_ids.discard(lease_id)

            if set(session.assigned_shards) == session.completed_shards:
                session.status = batchflow_pb2.SESSION_STATUS_COMPLETED
            else:
                session.status = batchflow_pb2.SESSION_STATUS_STREAMING

            return lease

    async def fail_shard_lease(
        self,
        worker_id: str,
        lease_id: str,
        last_cursor: Optional[batchflow_pb2.Cursor],
    ) -> LeaseState:
        async with self._lock:
            lease = self._leases[lease_id]
            if lease.worker_id != worker_id:
                raise PermissionError(
                    f"lease {lease_id} belongs to {lease.worker_id}, not {worker_id}"
                )

            lease.status = batchflow_pb2.LEASE_STATUS_FAILED
            lease.expires_at_ms = unix_ms_now()
            self._workers[worker_id].active_lease_ids.discard(lease_id)

            if last_cursor is not None:
                session = self._sessions[lease.session_id]
                session.cursor.CopyFrom(last_cursor)
                session.cursor.updated_at.CopyFrom(now_ts())
                session.updated_at_ms = unix_ms_now()

            return lease

    async def append_batch(
        self,
        session_id: str,
        lease_id: str,
        shard_id: str,
        attempt: int,
        payload_format: int,
        payload: bytes,
        record_count: int,
        source_start: int,
        source_end_exclusive: int,
        is_last_batch_for_lease: bool,
    ) -> BatchState:
        async with self._lock:
            session = self._sessions[session_id]
            batch = BatchState(
                batch_id=make_batch_id(),
                session_id=session_id,
                epoch=session.spec.epoch,
                rank=session.spec.rank,
                batch_index=session.next_stream_batch_index,
                lease_id=lease_id,
                shard_id=shard_id,
                attempt=attempt,
                payload_format=payload_format,
                payload=payload,
                record_count=record_count,
                source_start=source_start,
                source_end_exclusive=source_end_exclusive,
                is_last_batch_for_lease=is_last_batch_for_lease,
                emitted_at_ms=unix_ms_now(),
            )
            session.next_stream_batch_index += 1
            self._batches_by_session[session_id].append(batch)
            session.status = batchflow_pb2.SESSION_STATUS_STREAMING
            session.updated_at_ms = unix_ms_now()
            return batch

    async def get_batches_from(
        self,
        session_id: str,
        from_batch_index: int,
        max_batches: int = 0,
    ) -> List[BatchState]:
        async with self._lock:
            all_batches = self._batches_by_session[session_id]
            result = [b for b in all_batches if b.batch_index >= from_batch_index]
            if max_batches > 0:
                result = result[:max_batches]
            return result

    async def get_worker(self, worker_id: str) -> WorkerState:
        async with self._lock:
            return self._workers[worker_id]


class WorkerBatchPublisher:
    def __init__(self, store: DispatcherStore) -> None:
        self.store = store

    async def publish_batch(
        self,
        session_id: str,
        lease_id: str,
        shard_id: str,
        attempt: int,
        payload: bytes,
        record_count: int,
        source_start: int,
        source_end_exclusive: int,
        is_last_batch_for_lease: bool,
        payload_format: int = batchflow_pb2.PAYLOAD_FORMAT_JSONL,
    ) -> BatchState:
        return await self.store.append_batch(
            session_id=session_id,
            lease_id=lease_id,
            shard_id=shard_id,
            attempt=attempt,
            payload_format=payload_format,
            payload=payload,
            record_count=record_count,
            source_start=source_start,
            source_end_exclusive=source_end_exclusive,
            is_last_batch_for_lease=is_last_batch_for_lease,
        )


def lease_to_proto(lease: LeaseState) -> batchflow_pb2.ShardLease:
    return batchflow_pb2.ShardLease(
        lease_id=lease.lease_id,
        session_id=lease.session_id,
        worker_id=lease.worker_id,
        assignment=batchflow_pb2.ShardAssignment(
            shard_id=lease.shard_id,
            rank=lease.rank,
        ),
        attempt=lease.attempt,
        status=lease.status,
        leased_at=timestamp_from_ms(lease.leased_at_ms),
        expires_at=timestamp_from_ms(lease.expires_at_ms),
        start_record_offset=lease.start_record_offset,
    )