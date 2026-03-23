from __future__ import annotations

import asyncio
import logging

import grpc
from google.protobuf import timestamp_pb2

from batchflow.dispatcher.store import (
    DispatcherStore,
    lease_to_proto,
    now_ts,
    timestamp_from_ms,
)
from batchflow.generated import batchflow_pb2_grpc, batchflow_pb2

LOGGER = logging.getLogger("batchflow.dispatcher")


class DataService(batchflow_pb2_grpc.DataServiceServicer):
    def __init__(self, store: DispatcherStore) -> None:
        self.store = store

    async def RegisterDataset(self, request, context):
        state = await self.store.register_dataset(request.dataset)
        return batchflow_pb2.RegisterDatasetResponse(dataset=state.raw)

    async def GetDataset(self, request, context):
        try:
            state = await self.store.get_dataset(
                request.ref.dataset_id,
                request.ref.dataset_version,
            )
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        return batchflow_pb2.GetDatasetResponse(dataset=state.raw)

    async def RegisterPipeline(self, request, context):
        state = await self.store.register_pipeline(request.pipeline)
        return batchflow_pb2.RegisterPipelineResponse(pipeline=state.raw)

    async def GetPipeline(self, request, context):
        try:
            state = await self.store.get_pipeline(
                request.ref.pipeline_id,
                request.ref.pipeline_version,
            )
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        return batchflow_pb2.GetPipelineResponse(pipeline=state.raw)

    async def OpenSession(self, request, context):
        try:
            state = await self.store.open_session(request.spec)
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))

        return batchflow_pb2.OpenSessionResponse(
            session_id=state.session_id,
            accepted_spec=state.spec,
            initial_cursor=state.cursor,
            status=state.status,
            opened_at=now_ts(),
        )

    async def GetSession(self, request, context):
        try:
            state = await self.store.get_session(request.session_id)
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))

        return batchflow_pb2.GetSessionResponse(
            session=batchflow_pb2.SessionDescriptor(
                session_id=state.session_id,
                spec=state.spec,
                status=state.status,
                cursor=state.cursor,
                created_at=timestamp_from_ms(state.created_at_ms),
                updated_at=timestamp_from_ms(state.updated_at_ms),
            )
        )

    async def CheckpointSession(self, request, context):
        try:
            state = await self.store.checkpoint_session(request.session_id, request.cursor)
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))

        return batchflow_pb2.CheckpointSessionResponse(committed_cursor=state.cursor)

    async def CloseSession(self, request, context):
        try:
            state = await self.store.close_session(request.session_id, request.reason)
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))

        return batchflow_pb2.CloseSessionResponse(
            session_id=state.session_id,
            status=state.status,
            closed_at=now_ts(),
        )

    async def StreamBatches(self, request, context):
        session_id = request.session_id
        from_batch_index = int(request.from_batch_index)
        max_batches = int(request.max_batches)
        emitted = 0

        while True:
            try:
                session = await self.store.get_session(session_id)
                batches = await self.store.get_batches_from(
                    session_id,
                    from_batch_index,
                    max_batches=max_batches,
                )
            except KeyError as exc:
                await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))

            for batch in batches:
                yield batchflow_pb2.BatchEnvelope(
                    batch_id=batch.batch_id,
                    session_id=batch.session_id,
                    epoch=batch.epoch,
                    rank=batch.rank,
                    batch_index=batch.batch_index,
                    lease_id=batch.lease_id,
                    shard_id=batch.shard_id,
                    attempt=batch.attempt,
                    record_count=batch.record_count,
                    source_range=batchflow_pb2.RecordRange(
                        start_index=batch.source_start,
                        end_index_exclusive=batch.source_end_exclusive,
                    ),
                    is_last_batch_for_lease=batch.is_last_batch_for_lease,
                    end_of_session=False,
                    payload_format=batch.payload_format,
                    payload=batch.payload,
                    next_cursor=batchflow_pb2.Cursor(
                        session_id=batch.session_id,
                        epoch=batch.epoch,
                        rank=batch.rank,
                        last_committed_batch_index=batch.batch_index,
                        last_committed_batch_id=batch.batch_id,
                        current_lease_id=batch.lease_id,
                        current_shard_id=batch.shard_id,
                        shard_record_offset=batch.source_end_exclusive,
                        attempt=batch.attempt,
                        updated_at=now_ts(),
                    ),
                    emitted_at=timestamp_from_ms(batch.emitted_at_ms),
                )
                emitted += 1
                from_batch_index = batch.batch_index + 1
                if max_batches > 0 and emitted >= max_batches:
                    return

            if session.status in (
                batchflow_pb2.SESSION_STATUS_COMPLETED,
                batchflow_pb2.SESSION_STATUS_CLOSED,
                batchflow_pb2.SESSION_STATUS_FAILED,
            ):
                yield batchflow_pb2.BatchEnvelope(
                    batch_id="",
                    session_id=session_id,
                    epoch=session.spec.epoch,
                    rank=session.spec.rank,
                    batch_index=from_batch_index,
                    end_of_session=True,
                    emitted_at=now_ts(),
                )
                return

            await asyncio.sleep(0.2)

    async def AckBatch(self, request, context):
        return batchflow_pb2.AckBatchResponse(ok=True)

    async def RegisterWorker(self, request, context):
        state = await self.store.register_worker(request.info)
        return batchflow_pb2.RegisterWorkerResponse(
            worker=batchflow_pb2.WorkerDescriptor(
                info=state.info,
                status=state.status,
                registered_at=timestamp_from_ms(state.registered_at_ms),
                last_heartbeat_at=timestamp_from_ms(state.last_heartbeat_at_ms),
            )
        )
    
    async def HeartbeatWorker(self, request, context):
        try:
            state = await self.store.heartbeat_worker(
                request.worker_id,
                list(request.active_lease_ids),
            )
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))

        deadline = timestamp_pb2.Timestamp()
        deadline.FromMilliseconds(state.last_heartbeat_at_ms + 10_000)
        return batchflow_pb2.HeartbeatWorkerResponse(
            status=state.status,
            next_heartbeat_deadline=deadline,
        )
   

    async def AcquireShardLease(self, request, context):
        try:
            leases = await self.store.acquire_shard_leases(
                worker_id=request.worker_id,
                max_leases=max(1, int(request.max_leases or 1)),
                session_ids=list(request.session_ids),
            )
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))

        return batchflow_pb2.AcquireShardLeaseResponse(
            leases=[lease_to_proto(lease) for lease in leases]
        )

    async def RenewShardLease(self, request, context):
        try:
            lease = await self.store.renew_shard_lease(
                request.worker_id,
                request.lease_id,
                request.cursor if request.HasField("cursor") else None,
            )
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except PermissionError as exc:
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
        except ValueError as exc:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))

        return batchflow_pb2.RenewShardLeaseResponse(lease=lease_to_proto(lease))

    async def CompleteShardLease(self, request, context):
        try:
            lease = await self.store.complete_shard_lease(
                request.worker_id,
                request.lease_id,
                request.final_cursor,
            )
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except PermissionError as exc:
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))

        return batchflow_pb2.CompleteShardLeaseResponse(
            ok=True,
            status=lease.status,
        )

    async def FailShardLease(self, request, context):
        try:
            lease = await self.store.fail_shard_lease(
                request.worker_id,
                request.lease_id,
                request.last_cursor if request.HasField("last_cursor") else None,
            )
        except KeyError as exc:
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except PermissionError as exc:
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))

        return batchflow_pb2.FailShardLeaseResponse(
            ok=True,
            status=lease.status,
        )


async def start_server(
    store: DispatcherStore,
    host: str = "0.0.0.0",
    port: int = 50051,
) -> grpc.aio.Server:
    server = grpc.aio.server(
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ]
    )
    batchflow_pb2_grpc.add_DataServiceServicer_to_server(DataService(store), server)
    server.add_insecure_port(f"{host}:{port}")
    await server.start()
    LOGGER.info("starting dispatcher at %s:%s", host, port)
    return server


async def serve(host: str = "0.0.0.0", port: int = 50051) -> None:
    store = DispatcherStore(lease_ttl_seconds=30)
    server = await start_server(store=store, host=host, port=port)
    await server.wait_for_termination()