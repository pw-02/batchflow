from __future__ import annotations

"""
A minimal Python prototype for a framework-agnostic remote data service.

This file gives you a working in-process skeleton for:
- a dispatcher that manages sessions and shard assignment
- workers that read shard data and push records into session queues
- a client-side async iterable wrapper
- an optional PyTorch adapter shape

This is intentionally a prototype:
- no networking
- no persistent storage
- no fault tolerance
- no lease expiry
- no retries

Use it to validate control/data flow before building the real gRPC service.
"""

import asyncio
import contextlib
import dataclasses
import random
import uuid
from typing import Any, AsyncIterator, Callable, Dict, List, Optional


# -----------------------------------------------------------------------------
# Data model
# -----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Record:
    sample_id: str
    shard_id: str
    payload: Dict[str, Any]


@dataclasses.dataclass(frozen=True)
class Batch:
    session_id: str
    rank: int
    batch_index: int
    records: List[Record]


@dataclasses.dataclass(frozen=True)
class Shard:
    shard_id: str
    records: List[Dict[str, Any]]


@dataclasses.dataclass(frozen=True)
class DatasetManifest:
    dataset_name: str
    version: str
    shards: List[Shard]


@dataclasses.dataclass(frozen=True)
class PipelineSpec:
    name: str
    batch_size: int = 4
    shuffle: bool = True
    drop_last: bool = False


@dataclasses.dataclass
class SessionCursor:
    session_id: str
    rank: int
    epoch: int
    next_shard_index: int = 0
    emitted_batches: int = 0
    finished: bool = False


@dataclasses.dataclass(frozen=True)
class OpenSessionRequest:
    dataset_name: str
    dataset_version: str
    pipeline_name: str
    epoch: int
    rank: int
    world_size: int
    seed: int
    max_prefetch_batches: int = 8


@dataclasses.dataclass
class SessionState:
    session_id: str
    request: OpenSessionRequest
    assigned_shards: List[Shard]
    queue: asyncio.Queue[Optional[Batch]]
    cursor: SessionCursor
    active_workers: int = 0


# -----------------------------------------------------------------------------
# Registry
# -----------------------------------------------------------------------------


class Registry:
    def __init__(self) -> None:
        self._datasets: Dict[tuple[str, str], DatasetManifest] = {}
        self._pipelines: Dict[str, PipelineSpec] = {}

    def register_dataset(self, manifest: DatasetManifest) -> None:
        self._datasets[(manifest.dataset_name, manifest.version)] = manifest

    def register_pipeline(self, spec: PipelineSpec) -> None:
        self._pipelines[spec.name] = spec

    def get_dataset(self, dataset_name: str, version: str) -> DatasetManifest:
        key = (dataset_name, version)
        if key not in self._datasets:
            raise KeyError(f"Unknown dataset: {dataset_name}:{version}")
        return self._datasets[key]

    def get_pipeline(self, name: str) -> PipelineSpec:
        if name not in self._pipelines:
            raise KeyError(f"Unknown pipeline: {name}")
        return self._pipelines[name]


# -----------------------------------------------------------------------------
# Dispatcher
# -----------------------------------------------------------------------------


class Dispatcher:
    """
    In the real system this would be a networked service backed by durable state.
    Here it just manages session state in memory.
    """

    def __init__(self, registry: Registry) -> None:
        self.registry = registry
        self.sessions: Dict[str, SessionState] = {}
        self._lock = asyncio.Lock()

    async def open_session(self, req: OpenSessionRequest) -> SessionState:
        async with self._lock:
            manifest = self.registry.get_dataset(req.dataset_name, req.dataset_version)
            pipeline = self.registry.get_pipeline(req.pipeline_name)

            shards = list(manifest.shards)
            if pipeline.shuffle:
                rnd = random.Random(req.seed + req.epoch)
                rnd.shuffle(shards)

            # Deterministic shard partitioning by rank.
            assigned = shards[req.rank :: req.world_size]

            session_id = str(uuid.uuid4())
            state = SessionState(
                session_id=session_id,
                request=req,
                assigned_shards=assigned,
                queue=asyncio.Queue(maxsize=req.max_prefetch_batches),
                cursor=SessionCursor(
                    session_id=session_id,
                    rank=req.rank,
                    epoch=req.epoch,
                ),
            )
            self.sessions[session_id] = state
            return state

    async def get_session(self, session_id: str) -> SessionState:
        async with self._lock:
            if session_id not in self.sessions:
                raise KeyError(f"Unknown session_id={session_id}")
            return self.sessions[session_id]

    async def mark_worker_started(self, session_id: str) -> None:
        state = await self.get_session(session_id)
        state.active_workers += 1

    async def mark_worker_finished(self, session_id: str) -> None:
        state = await self.get_session(session_id)
        state.active_workers -= 1
        if state.active_workers == 0 and not state.cursor.finished:
            state.cursor.finished = True
            await state.queue.put(None)

    async def checkpoint(self, session_id: str) -> SessionCursor:
        state = await self.get_session(session_id)
        return dataclasses.replace(state.cursor)


# -----------------------------------------------------------------------------
# Source + transforms
# -----------------------------------------------------------------------------


class SourceReader:
    async def read_shard(self, shard: Shard) -> AsyncIterator[Record]:
        for idx, payload in enumerate(shard.records):
            await asyncio.sleep(0)  # cooperative scheduling
            yield Record(
                sample_id=f"{shard.shard_id}:{idx}",
                shard_id=shard.shard_id,
                payload=payload,
            )


Transform = Callable[[Record], Record]


def identity_transform(record: Record) -> Record:
    return record


def enrich_record(record: Record) -> Record:
    payload = dict(record.payload)
    payload["x2"] = payload["x"] * 2
    return Record(
        sample_id=record.sample_id,
        shard_id=record.shard_id,
        payload=payload,
    )


# -----------------------------------------------------------------------------
# Worker
# -----------------------------------------------------------------------------


class Worker:
    """
    In the real system this would be a separate process or container that:
    - polls for work
    - reads shards from storage
    - transforms + batches data
    - streams or stages the output
    """

    def __init__(
        self,
        dispatcher: Dispatcher,
        source_reader: SourceReader,
        transform: Transform = identity_transform,
        worker_name: Optional[str] = None,
    ) -> None:
        self.dispatcher = dispatcher
        self.source_reader = source_reader
        self.transform = transform
        self.worker_name = worker_name or f"worker-{uuid.uuid4().hex[:8]}"

    async def run_session(self, session_id: str) -> None:
        state = await self.dispatcher.get_session(session_id)
        pipeline = self.dispatcher.registry.get_pipeline(state.request.pipeline_name)

        await self.dispatcher.mark_worker_started(session_id)
        try:
            batch_index = state.cursor.emitted_batches

            remaining_shards = state.assigned_shards[state.cursor.next_shard_index :]
            for local_offset, shard in enumerate(remaining_shards):
                shard_idx = state.cursor.next_shard_index + local_offset
                batch_records: List[Record] = []

                async for record in self.source_reader.read_shard(shard):
                    batch_records.append(self.transform(record))

                    if len(batch_records) == pipeline.batch_size:
                        await state.queue.put(
                            Batch(
                                session_id=session_id,
                                rank=state.request.rank,
                                batch_index=batch_index,
                                records=batch_records,
                            )
                        )
                        batch_index += 1
                        state.cursor.emitted_batches = batch_index
                        batch_records = []

                state.cursor.next_shard_index = shard_idx + 1

                if batch_records and not pipeline.drop_last:
                    await state.queue.put(
                        Batch(
                            session_id=session_id,
                            rank=state.request.rank,
                            batch_index=batch_index,
                            records=batch_records,
                        )
                    )
                    batch_index += 1
                    state.cursor.emitted_batches = batch_index
        finally:
            await self.dispatcher.mark_worker_finished(session_id)


# -----------------------------------------------------------------------------
# Client
# -----------------------------------------------------------------------------


class RemoteSessionClient:
    """
    In the real system this would be a network client speaking gRPC.
    Here it just calls the in-memory dispatcher and launches a background worker.
    """

    def __init__(self, dispatcher: Dispatcher, worker_factory: Callable[[], Worker]) -> None:
        self.dispatcher = dispatcher
        self.worker_factory = worker_factory
        self._background_tasks: Dict[str, asyncio.Task[None]] = {}

    async def open(self, req: OpenSessionRequest) -> str:
        state = await self.dispatcher.open_session(req)
        worker = self.worker_factory()
        task = asyncio.create_task(worker.run_session(state.session_id))
        self._background_tasks[state.session_id] = task
        return state.session_id

    async def stream_batches(self, session_id: str) -> AsyncIterator[Batch]:
        state = await self.dispatcher.get_session(session_id)
        while True:
            item = await state.queue.get()
            if item is None:
                break
            yield item

    async def checkpoint(self, session_id: str) -> SessionCursor:
        return await self.dispatcher.checkpoint(session_id)

    async def close(self, session_id: str) -> None:
        task = self._background_tasks.pop(session_id, None)
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


# -----------------------------------------------------------------------------
# Optional PyTorch adapter shape
# -----------------------------------------------------------------------------


class TorchLikeRemoteIterable:
    """
    This deliberately avoids importing torch so the file stays dependency-free.

    In a real version, this would subclass:
        torch.utils.data.IterableDataset
    and return tensors or tensor-ready structures.
    """

    def __init__(self, client: RemoteSessionClient, req: OpenSessionRequest):
        self.client = client
        self.req = req

    async def __aiter__(self) -> AsyncIterator[List[Dict[str, Any]]]:
        session_id = await self.client.open(self.req)
        try:
            async for batch in self.client.stream_batches(session_id):
                yield [record.payload for record in batch.records]
        finally:
            await self.client.close(session_id)


# -----------------------------------------------------------------------------
# synthetic data
# -----------------------------------------------------------------------------


def build_synthetic_manifest(num_shards: int = 8, records_per_shard: int = 10) -> DatasetManifest:
    shards: List[Shard] = []
    for shard_idx in range(num_shards):
        rows = []
        for rec_idx in range(records_per_shard):
            rows.append(
                {
                    "x": shard_idx * 1000 + rec_idx,
                    "label": (shard_idx + rec_idx) % 3,
                }
            )
        shards.append(Shard(shard_id=f"shard-{shard_idx}", records=rows))

    return DatasetManifest(
        dataset_name="synthetic",
        version="v1",
        shards=shards,
    )


# -----------------------------------------------------------------------------
# synthetic / smoke test
# -----------------------------------------------------------------------------


async def run_one_rank_synthetic() -> None:
    registry = Registry()
    registry.register_dataset(build_synthetic_manifest())
    registry.register_pipeline(PipelineSpec(name="train", batch_size=3, shuffle=True))

    dispatcher = Dispatcher(registry)
    source_reader = SourceReader()

    def worker_factory() -> Worker:
        return Worker(
            dispatcher=dispatcher,
            source_reader=source_reader,
            transform=enrich_record,
        )

    client = RemoteSessionClient(dispatcher=dispatcher, worker_factory=worker_factory)

    req = OpenSessionRequest(
        dataset_name="synthetic",
        dataset_version="v1",
        pipeline_name="train",
        epoch=0,
        rank=0,
        world_size=1,
        seed=123,
        max_prefetch_batches=4,
    )

    session_id = await client.open(req)
    print(f"opened session: {session_id}")

    async for batch in client.stream_batches(session_id):
        xs = [r.payload["x"] for r in batch.records]
        x2s = [r.payload["x2"] for r in batch.records]
        labels = [r.payload["label"] for r in batch.records]
        print(
            f"batch_index={batch.batch_index} "
            f"rank={batch.rank} "
            f"records={len(batch.records)} "
            f"x={xs} x2={x2s} labels={labels}"
        )

    cursor = await client.checkpoint(session_id)
    print("final cursor:", cursor)

    await client.close(session_id)


async def run_two_rank_synthetic() -> None:
    registry = Registry()
    registry.register_dataset(build_synthetic_manifest(num_shards=6, records_per_shard=5))
    registry.register_pipeline(PipelineSpec(name="train", batch_size=2, shuffle=False))

    dispatcher = Dispatcher(registry)
    source_reader = SourceReader()

    def worker_factory() -> Worker:
        return Worker(
            dispatcher=dispatcher,
            source_reader=source_reader,
            transform=identity_transform,
        )

    client = RemoteSessionClient(dispatcher=dispatcher, worker_factory=worker_factory)

    req_rank0 = OpenSessionRequest(
        dataset_name="synthetic",
        dataset_version="v1",
        pipeline_name="train",
        epoch=0,
        rank=0,
        world_size=2,
        seed=7,
        max_prefetch_batches=4,
    )
    req_rank1 = OpenSessionRequest(
        dataset_name="synthetic",
        dataset_version="v1",
        pipeline_name="train",
        epoch=0,
        rank=1,
        world_size=2,
        seed=7,
        max_prefetch_batches=4,
    )

    session0 = await client.open(req_rank0)
    session1 = await client.open(req_rank1)

    async def consume(name: str, session_id: str) -> None:
        print(f"\n{name} session={session_id}")
        async for batch in client.stream_batches(session_id):
            sample_ids = [r.sample_id for r in batch.records]
            shard_ids = sorted({r.shard_id for r in batch.records})
            print(
                f"{name}: batch={batch.batch_index} "
                f"shards={shard_ids} "
                f"samples={sample_ids}"
            )

    await asyncio.gather(
        consume("rank0", session0),
        consume("rank1", session1),
    )

    await client.close(session0)
    await client.close(session1)


async def main() -> None:
    print("=== one-rank synthetic ===")
    await run_one_rank_synthetic()

    print("\n=== two-rank synthetic ===")
    await run_two_rank_synthetic()


if __name__ == "__main__":
    asyncio.run(main())