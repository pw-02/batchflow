from __future__ import annotations

import asyncio
import json
import uuid

import pytest
import grpc

from batchflow.dispatcher.service import DataService
from batchflow.dispatcher.store import DispatcherStore
from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc
from batchflow.worker.runtime import run_worker_with_local_store


async def _start_test_server(
    store: DispatcherStore,
    host: str = "127.0.0.1",
    port: int = 50071,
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
    return server


@pytest.mark.asyncio
async def test_end_to_end_streaming_flow():
    host = "127.0.0.1"
    port = 50071
    addr = f"{host}:{port}"

    store = DispatcherStore(lease_ttl_seconds=30)
    server = await _start_test_server(store=store, host=host, port=port)

    worker_task = asyncio.create_task(
        run_worker_with_local_store(
            store=store,
            dispatcher_addr=addr,
        )
    )

    channel = grpc.aio.insecure_channel(
        addr,
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ],
    )
    stub = batchflow_pb2_grpc.DataServiceStub(channel)

    session_id = None
    session_closed = False

    try:
        # Register dataset
        reg_dataset_resp = await stub.RegisterDataset(
            batchflow_pb2.RegisterDatasetRequest(
                dataset=batchflow_pb2.DatasetDescriptor(
                    ref=batchflow_pb2.DatasetRef(
                        dataset_id="test-dataset",
                        dataset_version="v1",
                    ),
                    uri="memory://test",
                    format="jsonl",
                    shard_count=4,
                )
            )
        )
        assert reg_dataset_resp.dataset.ref.dataset_id == "test-dataset"
        assert reg_dataset_resp.dataset.shard_count == 4

        # Register pipeline
        reg_pipeline_resp = await stub.RegisterPipeline(
            batchflow_pb2.RegisterPipelineRequest(
                pipeline=batchflow_pb2.PipelineDescriptor(
                    ref=batchflow_pb2.PipelineRef(
                        pipeline_id="test-pipeline",
                        pipeline_version="v1",
                    ),
                    name="test-pipeline",
                    batching=batchflow_pb2.BatchingPolicy(
                        batch_size=4,
                        drop_last=False,
                    ),
                    shuffle=batchflow_pb2.ShufflePolicy(
                        enabled=False,
                        seed=123,
                        shuffle_buffer_size=0,
                        reshuffle_each_epoch=False,
                    ),
                )
            )
        )
        assert reg_pipeline_resp.pipeline.ref.pipeline_id == "test-pipeline"
        assert reg_pipeline_resp.pipeline.batching.batch_size == 4

        # Open session
        open_resp = await stub.OpenSession(
            batchflow_pb2.OpenSessionRequest(
                spec=batchflow_pb2.SessionSpec(
                    job_id=f"test-job-{uuid.uuid4().hex[:8]}",
                    dataset=batchflow_pb2.DatasetRef(
                        dataset_id="test-dataset",
                        dataset_version="v1",
                    ),
                    pipeline=batchflow_pb2.PipelineRef(
                        pipeline_id="test-pipeline",
                        pipeline_version="v1",
                    ),
                    epoch=0,
                    rank=0,
                    world_size=1,
                    seed=123,
                    delivery_semantics=batchflow_pb2.DELIVERY_SEMANTICS_AT_LEAST_ONCE,
                    max_inflight_batches=8,
                    target_prefetch_batches=8,
                )
            )
        )
        session_id = open_resp.session_id
        assert session_id
        assert open_resp.accepted_spec.job_id.startswith("test-job-")

        # Stream and validate batches
        stream = stub.StreamBatches(
            batchflow_pb2.StreamBatchesRequest(
                session_id=session_id,
                from_batch_index=0,
            )
        )

        received_batches = []
        received_rows = 0
        last_batch_index = -1
        final_cursor = None
        saw_end_of_session = False

        async for batch in stream:
            if batch.end_of_session:
                saw_end_of_session = True
                break

            received_batches.append(batch)
            assert batch.session_id == session_id
            assert batch.batch_index > last_batch_index
            last_batch_index = batch.batch_index

            rows = json.loads(batch.payload.decode("utf-8"))
            assert isinstance(rows, list)
            assert len(rows) > 0
            assert batch.record_count == len(rows)

            for row in rows:
                assert "sample_id" in row
                assert "x" in row
                assert "x2" in row
                assert "label" in row
                assert row["x2"] == row["x"] * 2

            received_rows += len(rows)
            final_cursor = batch.next_cursor

            # Checkpoint periodically
            if len(received_batches) % 2 == 0:
                ckpt_resp = await stub.CheckpointSession(
                    batchflow_pb2.CheckpointSessionRequest(
                        session_id=session_id,
                        cursor=final_cursor,
                    )
                )
                assert ckpt_resp.committed_cursor.session_id == session_id

        assert saw_end_of_session, "expected end_of_session marker"
        assert len(received_batches) > 0, "expected at least one batch"
        assert received_rows > 0, "expected at least one row"
        assert final_cursor is not None

        # Final checkpoint
        ckpt_resp = await stub.CheckpointSession(
            batchflow_pb2.CheckpointSessionRequest(
                session_id=session_id,
                cursor=final_cursor,
            )
        )
        assert ckpt_resp.committed_cursor.last_committed_batch_index == final_cursor.last_committed_batch_index

        # Session should be completed or streaming/closed depending on timing
        get_resp = await stub.GetSession(
            batchflow_pb2.GetSessionRequest(session_id=session_id)
        )
        assert get_resp.session.session_id == session_id
        assert get_resp.session.status in (
            batchflow_pb2.SESSION_STATUS_STREAMING,
            batchflow_pb2.SESSION_STATUS_COMPLETED,
            batchflow_pb2.SESSION_STATUS_CLOSED,
        )

        # Close session explicitly
        close_resp = await stub.CloseSession(
            batchflow_pb2.CloseSessionRequest(
                session_id=session_id,
                reason="test complete",
            )
        )
        assert close_resp.session_id == session_id
        assert close_resp.status == batchflow_pb2.SESSION_STATUS_CLOSED
        session_closed = True

    finally:
        if not session_closed and session_id:
            try:
                await stub.CloseSession(
                    batchflow_pb2.CloseSessionRequest(
                        session_id=session_id,
                        reason="test cleanup",
                    )
                )
            except Exception:
                pass

        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass

        await channel.close()
        await server.stop(grace=1)