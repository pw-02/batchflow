from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, List, Optional

import grpc

from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc

LOGGER = logging.getLogger("batchflow.trainer")


@dataclass
class TrainerConfig:
    dispatcher_addr: str = "localhost:50051"

    dataset_id: str = "demo-dataset"
    dataset_version: str = "v1"

    pipeline_id: str = "demo-pipeline"
    pipeline_version: str = "v1"

    job_id: str = "demo-job"
    epoch: int = 0
    rank: int = 0
    world_size: int = 1
    seed: int = 123

    dataset_uri: str = "memory://demo"
    dataset_format: str = "jsonl"
    dataset_shard_count: int = 8

    batch_size: int = 4
    drop_last: bool = False
    shuffle_enabled: bool = False
    shuffle_seed: int = 123
    shuffle_buffer_size: int = 0
    reshuffle_each_epoch: bool = False

    target_prefetch_batches: int = 8
    max_inflight_batches: int = 8
    checkpoint_every_n_batches: int = 2

    stop_on_end_of_session: bool = True


class TrainerClient:
    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        self.channel: Optional[grpc.aio.Channel] = None
        self.stub: Optional[batchflow_pb2_grpc.DataServiceStub] = None

    async def connect(self) -> None:
        self.channel = grpc.aio.insecure_channel(
            self.config.dispatcher_addr,
            options=[
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ],
        )
        self.stub = batchflow_pb2_grpc.DataServiceStub(self.channel)

    async def close(self) -> None:
        if self.channel is not None:
            await self.channel.close()

    async def register_dataset(self) -> batchflow_pb2.RegisterDatasetResponse:
        assert self.stub is not None

        req = batchflow_pb2.RegisterDatasetRequest(
            dataset=batchflow_pb2.DatasetDescriptor(
                ref=batchflow_pb2.DatasetRef(
                    dataset_id=self.config.dataset_id,
                    dataset_version=self.config.dataset_version,
                ),
                uri=self.config.dataset_uri,
                format=self.config.dataset_format,
                shard_count=self.config.dataset_shard_count,
            )
        )
        resp = await self.stub.RegisterDataset(req)
        LOGGER.info(
            "registered dataset id=%s version=%s shard_count=%s",
            resp.dataset.ref.dataset_id,
            resp.dataset.ref.dataset_version,
            resp.dataset.shard_count,
        )
        return resp

    async def register_pipeline(self) -> batchflow_pb2.RegisterPipelineResponse:
        assert self.stub is not None

        req = batchflow_pb2.RegisterPipelineRequest(
            pipeline=batchflow_pb2.PipelineDescriptor(
                ref=batchflow_pb2.PipelineRef(
                    pipeline_id=self.config.pipeline_id,
                    pipeline_version=self.config.pipeline_version,
                ),
                name=self.config.pipeline_id,
                batching=batchflow_pb2.BatchingPolicy(
                    batch_size=self.config.batch_size,
                    drop_last=self.config.drop_last,
                ),
                shuffle=batchflow_pb2.ShufflePolicy(
                    enabled=self.config.shuffle_enabled,
                    seed=self.config.shuffle_seed,
                    shuffle_buffer_size=self.config.shuffle_buffer_size,
                    reshuffle_each_epoch=self.config.reshuffle_each_epoch,
                ),
            )
        )
        resp = await self.stub.RegisterPipeline(req)
        LOGGER.info(
            "registered pipeline id=%s version=%s batch_size=%s",
            resp.pipeline.ref.pipeline_id,
            resp.pipeline.ref.pipeline_version,
            resp.pipeline.batching.batch_size,
        )
        return resp

    async def open_session(self) -> batchflow_pb2.OpenSessionResponse:
        assert self.stub is not None

        req = batchflow_pb2.OpenSessionRequest(
            spec=batchflow_pb2.SessionSpec(
                job_id=self.config.job_id,
                dataset=batchflow_pb2.DatasetRef(
                    dataset_id=self.config.dataset_id,
                    dataset_version=self.config.dataset_version,
                ),
                pipeline=batchflow_pb2.PipelineRef(
                    pipeline_id=self.config.pipeline_id,
                    pipeline_version=self.config.pipeline_version,
                ),
                epoch=self.config.epoch,
                rank=self.config.rank,
                world_size=self.config.world_size,
                seed=self.config.seed,
                delivery_semantics=batchflow_pb2.DELIVERY_SEMANTICS_AT_LEAST_ONCE,
                max_inflight_batches=self.config.max_inflight_batches,
                target_prefetch_batches=self.config.target_prefetch_batches,
            )
        )
        resp = await self.stub.OpenSession(req)
        LOGGER.info(
            "opened session session_id=%s rank=%s world_size=%s",
            resp.session_id,
            resp.accepted_spec.rank,
            resp.accepted_spec.world_size,
        )
        return resp

    async def checkpoint_session(
        self,
        session_id: str,
        cursor: batchflow_pb2.Cursor,
    ) -> batchflow_pb2.CheckpointSessionResponse:
        assert self.stub is not None
        resp = await self.stub.CheckpointSession(
            batchflow_pb2.CheckpointSessionRequest(
                session_id=session_id,
                cursor=cursor,
            )
        )
        LOGGER.info(
            "checkpointed session_id=%s batch_index=%s batch_id=%s",
            session_id,
            resp.committed_cursor.last_committed_batch_index,
            resp.committed_cursor.last_committed_batch_id,
        )
        return resp

    async def close_session(self, session_id: str, reason: str = "trainer finished"):
        assert self.stub is not None
        resp = await self.stub.CloseSession(
            batchflow_pb2.CloseSessionRequest(
                session_id=session_id,
                reason=reason,
            )
        )
        LOGGER.info(
            "closed session session_id=%s status=%s",
            resp.session_id,
            resp.status,
        )
        return resp

    @staticmethod
    def decode_payload(batch: batchflow_pb2.BatchEnvelope) -> List[Any]:
        if batch.payload_format == batchflow_pb2.PAYLOAD_FORMAT_JSONL:
            return json.loads(batch.payload.decode("utf-8"))
        if batch.payload_format == batchflow_pb2.PAYLOAD_FORMAT_RAW_BYTES:
            return [batch.payload]
        raise ValueError(f"unsupported payload_format={batch.payload_format}")

    async def consume_stream(self) -> None:
        assert self.stub is not None

        await self.register_dataset()
        await self.register_pipeline()
        open_resp = await self.open_session()

        session_id = open_resp.session_id
        stream = self.stub.StreamBatches(
            batchflow_pb2.StreamBatchesRequest(
                session_id=session_id,
                from_batch_index=0,
            )
        )

        batches_seen = 0
        last_cursor: Optional[batchflow_pb2.Cursor] = None

        try:
            async for batch in stream:
                if batch.end_of_session:
                    LOGGER.info(
                        "received end_of_session session_id=%s next_batch_index=%s",
                        batch.session_id,
                        batch.batch_index,
                    )
                    break

                rows = self.decode_payload(batch)
                batches_seen += 1
                last_cursor = batch.next_cursor

                LOGGER.info(
                    "received batch session_id=%s batch_index=%s lease_id=%s shard_id=%s records=%s",
                    batch.session_id,
                    batch.batch_index,
                    batch.lease_id,
                    batch.shard_id,
                    len(rows),
                )

                # Print a tiny preview for dev.
                if rows:
                    LOGGER.info("first record preview=%s", rows[0])

                if (
                    self.config.checkpoint_every_n_batches > 0
                    and batches_seen % self.config.checkpoint_every_n_batches == 0
                    and last_cursor is not None
                ):
                    await self.checkpoint_session(session_id=session_id, cursor=last_cursor)

            if last_cursor is not None:
                await self.checkpoint_session(session_id=session_id, cursor=last_cursor)

            if self.config.stop_on_end_of_session:
                await self.close_session(session_id=session_id)

        finally:
            await self.close()


async def run_trainer(config: Optional[TrainerConfig] = None) -> None:
    logging.basicConfig(level=logging.INFO)
    client = TrainerClient(config or TrainerConfig())
    await client.connect()
    await client.consume_stream()


if __name__ == "__main__":
    asyncio.run(run_trainer())