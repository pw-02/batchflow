from __future__ import annotations
from typing import  Optional
import grpc
from batchflow.proto import batchflow_pb2
from batchflow.proto import batchflow_pb2_grpc

class CoordinatorGrpcClient:

    def __init__(self, coordinator_address: str) -> None:
        self.coordinator_address = coordinator_address
        self.channel: Optional[grpc.Channel] = None
        self.stub: Optional[batchflow_pb2_grpc.CoordinatorServiceStub] = None

    def connect(self) -> None:
        self.channel = grpc.insecure_channel(
            self.coordinator_address,
            options=[
                ("grpc.max_send_message_length", 256 * 1024 * 1024),
                ("grpc.max_receive_message_length", 256 * 1024 * 1024),
            ],
        )
        self.stub = batchflow_pb2_grpc.CoordinatorServiceStub(self.channel)

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()

    def register_worker(
        self,
        worker_id: str,
        hostname: str,
        metadata: dict[str, str] | None = None,
    ) -> batchflow_pb2.RegisterWorkerResponse:
        assert self.stub is not None
        return self.stub.RegisterWorker(
            batchflow_pb2.RegisterWorkerRequest(
                worker_id=worker_id,
                hostname=hostname,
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
    ) -> batchflow_pb2.PollMaterializeBatchTaskResponse:
        assert self.stub is not None
        return self.stub.PollMaterializeBatchTask(
            batchflow_pb2.PollMaterializeBatchTaskRequest(worker_id=worker_id)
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
    ) -> batchflow_pb2.CompleteMaterializeBatchTaskResponse:
        assert self.stub is not None
        return self.stub.CompleteMaterializeBatchTask(
            batchflow_pb2.CompleteMaterializeBatchTaskRequest(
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
    ) -> batchflow_pb2.FailMaterializeBatchTaskResponse:
        assert self.stub is not None
        return self.stub.FailMaterializeBatchTask(
            batchflow_pb2.FailMaterializeBatchTaskRequest(
                task_id=task_id,
                worker_id=worker_id,
                reason=reason,
            )
        )
