from __future__ import annotations

import asyncio
import logging
import uuid

from batchflow.dispatcher.service import DataService
from batchflow.dispatcher.store import DispatcherStore
from batchflow.generated import batchflow_pb2_grpc
from batchflow.trainer.client import TrainerConfig, run_trainer
from batchflow.worker.runtime import run_worker_with_local_store

import grpc


async def start_dispatcher_server(
    store: DispatcherStore,
    host: str = "127.0.0.1",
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
    logging.getLogger("batchflow.dev").info(
        "dispatcher started on %s:%s", host, port
    )
    return server


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    host = "127.0.0.1"
    port = 50051
    dispatcher_addr = f"{host}:{port}"

    store = DispatcherStore(lease_ttl_seconds=30)
    server = await start_dispatcher_server(store=store, host=host, port=port)

    worker_task = asyncio.create_task(
        run_worker_with_local_store(
            store=store,
            dispatcher_addr=dispatcher_addr,
        )
    )

    trainer_task = asyncio.create_task(
        run_trainer(
            TrainerConfig(
                dispatcher_addr=dispatcher_addr,
                dataset_id="demo-dataset",
                dataset_version="v1",
                pipeline_id="demo-pipeline",
                pipeline_version="v1",
                job_id=f"demo-job-{uuid.uuid4().hex[:8]}",
                epoch=0,
                rank=0,
                world_size=1,
                seed=123,
                dataset_uri="memory://demo",
                dataset_format="jsonl",
                dataset_shard_count=6,
                batch_size=4,
                checkpoint_every_n_batches=2,
                target_prefetch_batches=8,
                max_inflight_batches=8,
            )
        )
    )

    try:
        await trainer_task
    finally:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass

        await server.stop(grace=1)


if __name__ == "__main__":
    asyncio.run(main())