from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional

import grpc
from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc
from batchflow.trainer.pytorch_dataset_mp import TrainerRuntimeFeedbackState, BatchFlowTorchConfig

class PlannerGrpcClient:
    def __init__(self, planner_addr: str) -> None:
        self.planner_addr = planner_addr
        self.channel: Optional[grpc.Channel] = None
        self.stub: Optional[batchflow_pb2_grpc.PlannerServiceStub] = None

    def connect(self) -> None:
        self.channel = grpc.insecure_channel(
            self.planner_addr,
            options=[
                ("grpc.max_send_message_length", 256 * 1024 * 1024),
                ("grpc.max_receive_message_length", 256 * 1024 * 1024),
            ],
        )
        self.stub = batchflow_pb2_grpc.PlannerServiceStub(self.channel)

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()
            self.channel = None
            self.stub = None

    def _require_stub(self) -> batchflow_pb2_grpc.PlannerServiceStub:
        if self.stub is None:
            raise RuntimeError("PlannerGrpcClient is not connected")
        return self.stub

    def open_job(self, config: BatchFlowTorchConfig) -> batchflow_pb2.OpenJobResponse:
        return self._require_stub().OpenJob(
            batchflow_pb2.OpenJobRequest(
                job_id=config.job_id,
                dataset_id=config.dataset_id,
                dataset_version=config.dataset_version,
                pipeline_id=config.pipeline_id,
                pipeline_version=config.pipeline_version,
                epoch=config.epoch,
                rank=config.rank,
                world_size=config.world_size,
                batch_size=config.batch_size,
                drop_last=config.drop_last,
                shuffle=config.shuffle,
                seed=config.seed,
            )
        )

    def get_next_batch(
        self,
        job_id: str,
        *,
        runtime_feedback: TrainerRuntimeFeedbackState | None = None,
        timeout_seconds: Optional[float] = None,
    ) -> batchflow_pb2.GetNextBatchResponse:
        req = batchflow_pb2.GetNextBatchRequest(job_id=job_id)

        if runtime_feedback is not None:
            req.runtime_feedback.data_bottleneck_percent = runtime_feedback.data_bottleneck_percent
            req.runtime_feedback.avg_data_time_sec = runtime_feedback.avg_data_time_sec
            req.runtime_feedback.avg_compute_time_sec = runtime_feedback.avg_compute_time_sec
            req.runtime_feedback.avg_planner_wait_total_time_sec = runtime_feedback.avg_planner_wait_total_time_sec
            req.runtime_feedback.avg_planner_pending_polls = runtime_feedback.avg_planner_pending_polls

        return self._require_stub().GetNextBatch(
            req,
            timeout=timeout_seconds,
        )

    def commit_batch(
        self,
        *,
        job_id: str,
        batch_id: str,
        batch_index: int,
        timeout_seconds: Optional[float] = None,
    ) -> batchflow_pb2.CommitBatchResponse:
        return self._require_stub().CommitBatch(
            batchflow_pb2.CommitBatchRequest(
                job_id=job_id,
                batch_id=batch_id,
                batch_index=batch_index,
            ),
            timeout=timeout_seconds,
        )

    def close_job(
        self,
        *,
        job_id: str,
        reason: str,
        status: int = batchflow_pb2.JOB_STATUS_CANCELLED,
        timeout_seconds: Optional[float] = None,
    ) -> batchflow_pb2.CloseJobResponse:
        return self._require_stub().CloseJob(
            batchflow_pb2.CloseJobRequest(
                job_id=job_id,
                reason=reason,
                status=status,
            ),
            timeout=timeout_seconds,
        )
