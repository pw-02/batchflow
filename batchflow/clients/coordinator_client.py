from __future__ import annotations

from typing import Optional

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
            self.channel = None
            self.stub = None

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
                metadata=_dict_to_kv_list(metadata),
            )
        )

    def heartbeat_worker(self, worker_id: str) -> batchflow_pb2.HeartbeatWorkerResponse:
        assert self.stub is not None
        return self.stub.HeartbeatWorker(
            batchflow_pb2.HeartbeatWorkerRequest(
                worker_id=worker_id,
            )
        )

    def poll_materialize_batch_task(
        self,
        worker_id: str,
    ) -> batchflow_pb2.PollMaterializeBatchTaskResponse:
        assert self.stub is not None
        return self.stub.PollMaterializeBatchTask(
            batchflow_pb2.PollMaterializeBatchTaskRequest(
                worker_id=worker_id,
            )
        )

    def complete_materialize_batch_task(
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
                metadata=_dict_to_kv_list(metadata),
            )
        )

    def fail_materialize_batch_task(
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

    # Temporary compatibility aliases while old call sites are being removed.
    def poll_materialization_task(
        self,
        worker_id: str,
    ) -> batchflow_pb2.PollMaterializeBatchTaskResponse:
        return self.poll_materialize_batch_task(worker_id)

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
        return self.complete_materialize_batch_task(
            task_id=task_id,
            worker_id=worker_id,
            location=location,
            size_bytes=size_bytes,
            storage_class=storage_class,
            expires_at_ms=expires_at_ms,
            metadata=metadata,
        )

    def fail_materialization_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        reason: str,
    ) -> batchflow_pb2.FailMaterializeBatchTaskResponse:
        return self.fail_materialize_batch_task(
            task_id=task_id,
            worker_id=worker_id,
            reason=reason,
        )


def _dict_to_kv_list(
    metadata: dict[str, str] | None,
) -> list[batchflow_pb2.KeyValue]:
    return [
        batchflow_pb2.KeyValue(key=str(key), value=str(value))
        for key, value in (metadata or {}).items()
    ]