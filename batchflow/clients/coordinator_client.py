from __future__ import annotations

from typing import Optional

import grpc

from batchflow.proto import batchflow_pb2
from batchflow.proto import batchflow_pb2_grpc

def _dict_to_kv_list(
    metadata: dict[str, str] | None,
) -> list[batchflow_pb2.KeyValue]:
    return [
        batchflow_pb2.KeyValue(key=str(key), value=str(value))
        for key, value in (metadata or {}).items()
    ]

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





    def start_job(
        self,
        *,
        job_id: str,
        dataset_id: str,
        lookahead_batches: int,
    ) -> batchflow_pb2.StartJobResponse:
        assert self.stub is not None
        return self.stub.StartJob(
            batchflow_pb2.StartJobRequest(
                job_id=job_id,
                dataset_id=dataset_id,
                lookahead_batches=lookahead_batches,
            )
        )

    def get_next_batch(self, job_id: str) -> batchflow_pb2.GetNextBatchResponse:
        assert self.stub is not None
        return self.stub.GetNextBatch(
            batchflow_pb2.GetNextBatchRequest(job_id=job_id)
        )

    def commit_batch(
        self,
        *,
        job_id: str,
        batch_id: str,
        epoch: int,
        batch_index: int,
    ) -> batchflow_pb2.CommitBatchResponse:
        assert self.stub is not None
        return self.stub.CommitBatch(
            batchflow_pb2.CommitBatchRequest(
                job_id=job_id,
                batch_id=batch_id,
                epoch=epoch,
                batch_index=batch_index,
            )
        )

    def finish_job(
        self,
        *,
        job_id: str,
        reason: str,
        status: int,
    ) -> batchflow_pb2.FinishJobResponse:
        assert self.stub is not None
        return self.stub.FinishJob(
            batchflow_pb2.FinishJobRequest(
                job_id=job_id,
                reason=reason,
                status=status,
            )
        )



