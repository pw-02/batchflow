from __future__ import annotations

import grpc
from concurrent import futures
from typing import Dict, List

from batchflow.common.models import (
    BatchHandle,
    DatasetManifest,
    DeliveryMode,
    JobStatus,
    SampleRef,
    StorageClass,
)
from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc
from batchflow.coordinator.service import (
    CloseJobRequest,
    CommitBatchRequest,
    CompleteTaskRequest,
    FailTaskRequest,
    GetNextBatchRequest,
    OpenJobRequest,
    CoordinatorStore,
    PollTaskRequest,
    TrainerRuntimeFeedback,
)


def _kv_list_to_dict(items) -> Dict[str, str]:
    return {item.key: item.value for item in items}


def _dict_to_kv_list(d: Dict[str, str] | None) -> List[batchflow_pb2.KeyValue]:
    if not d:
        return []
    return [batchflow_pb2.KeyValue(key=str(k), value=str(v)) for k, v in d.items()]


def _proto_storage_class_to_model(value: int) -> StorageClass:
    if value == batchflow_pb2.STORAGE_CLASS_REUSABLE:
        return StorageClass.REUSABLE
    if value == batchflow_pb2.STORAGE_CLASS_TRANSIENT:
        return StorageClass.TRANSIENT
    raise ValueError(f"unknown storage class value: {value}")


def _model_storage_class_to_proto(value: StorageClass) -> int:
    if value == StorageClass.REUSABLE:
        return batchflow_pb2.STORAGE_CLASS_REUSABLE
    if value == StorageClass.TRANSIENT:
        return batchflow_pb2.STORAGE_CLASS_TRANSIENT
    return batchflow_pb2.STORAGE_CLASS_UNSPECIFIED


def _model_delivery_mode_to_proto(value: DeliveryMode) -> int:
    if value == DeliveryMode.CACHE:
        return batchflow_pb2.DELIVERY_MODE_CACHE
    if value == DeliveryMode.TRANSIENT:
        return batchflow_pb2.DELIVERY_MODE_TRANSIENT
    if value == DeliveryMode.PENDING:
        return batchflow_pb2.DELIVERY_MODE_PENDING
    if value == DeliveryMode.FAILED:
        return batchflow_pb2.DELIVERY_MODE_FAILED
    return batchflow_pb2.DELIVERY_MODE_UNSPECIFIED


def _proto_job_status_to_model(value: int) -> JobStatus:
    if value == batchflow_pb2.JOB_STATUS_OPEN:
        return JobStatus.OPEN
    if value == batchflow_pb2.JOB_STATUS_COMPLETED:
        return JobStatus.COMPLETED
    if value == batchflow_pb2.JOB_STATUS_CANCELLED:
        return JobStatus.CANCELLED
    if value == batchflow_pb2.JOB_STATUS_FAILED:
        return JobStatus.FAILED
    return JobStatus.CANCELLED


def _model_job_status_to_proto(value: JobStatus) -> int:
    if value == JobStatus.OPEN:
        return batchflow_pb2.JOB_STATUS_OPEN
    if value == JobStatus.COMPLETED:
        return batchflow_pb2.JOB_STATUS_COMPLETED
    if value == JobStatus.CANCELLED:
        return batchflow_pb2.JOB_STATUS_CANCELLED
    if value == JobStatus.FAILED:
        return batchflow_pb2.JOB_STATUS_FAILED
    return batchflow_pb2.JOB_STATUS_UNSPECIFIED


def _sample_ref_proto_to_model(pb: batchflow_pb2.SampleRef) -> SampleRef:
    return SampleRef(
        sample_id=pb.sample_id,
        shard_id=pb.shard_id,
        offset=int(pb.offset),
        source_uri=pb.source_uri,
        metadata=_kv_list_to_dict(pb.metadata),
    )


def _sample_ref_model_to_proto(s: SampleRef) -> batchflow_pb2.SampleRef:
    return batchflow_pb2.SampleRef(
        sample_id=s.sample_id,
        shard_id=s.shard_id,
        offset=s.offset,
        source_uri=s.source_uri,
        metadata=_dict_to_kv_list(s.metadata),
    )


def _dataset_manifest_proto_to_model(pb: batchflow_pb2.DatasetManifest) -> DatasetManifest:
    return DatasetManifest(
        dataset_id=pb.dataset_id,
        dataset_version=pb.dataset_version,
        samples=[_sample_ref_proto_to_model(s) for s in pb.samples],
        metadata=_kv_list_to_dict(pb.metadata),
    )


def _batch_handle_model_to_proto(handle: BatchHandle) -> batchflow_pb2.BatchHandle:
    return batchflow_pb2.BatchHandle(
        batch_id=handle.batch_id,
        cache_key=handle.cache_key,
        delivery_mode=_model_delivery_mode_to_proto(handle.delivery_mode),
        location=handle.location,
        expires_at_ms=handle.expires_at_ms or 0,
        metadata=_dict_to_kv_list(handle.metadata),
    )


def _batch_spec_model_to_proto(spec) -> batchflow_pb2.BatchSpec:
    return batchflow_pb2.BatchSpec(
        batch_id=spec.batch_id,
        cache_key=spec.cache_key,
        job_id=spec.job_id,
        dataset_id=spec.dataset_id,
        dataset_version=spec.dataset_version,
        pipeline_id=spec.pipeline_id,
        pipeline_version=spec.pipeline_version,
        epoch=spec.epoch,
        batch_index=spec.batch_index,
        rank=spec.rank,
        world_size=spec.world_size,
        batch_size=spec.batch_size,
        ordered_samples=[_sample_ref_model_to_proto(s) for s in spec.ordered_samples],
        transform_seed=spec.transform_seed,
        planned_at_ms=spec.planned_at_ms,
        metadata=_dict_to_kv_list(spec.metadata),
    )


def _task_state_model_to_proto(task_state) -> batchflow_pb2.MaterializationTask:
    task = task_state.task
    return batchflow_pb2.MaterializationTask(
        task_id=task.task_id,
        batch_spec=_batch_spec_model_to_proto(task.batch_spec),
        priority=task.priority,
        storage_class=_model_storage_class_to_proto(task.storage_class),
        created_at_ms=task.created_at_ms,
        not_before_ms=task.not_before_ms,
        metadata=_dict_to_kv_list(task.metadata),
    )


class CoordinatorServiceServicer(batchflow_pb2_grpc.CoordinatorServiceServicer):
    def __init__(self, coordinator_service: CoordinatorStore) -> None:
        self.coordinator_service = coordinator_service

    def RegisterDataset(self, request, context):
        manifest = _dataset_manifest_proto_to_model(request.manifest)
        self.coordinator_service.register_dataset(manifest)

        return batchflow_pb2.RegisterDatasetResponse(
            dataset_id=manifest.dataset_id,
            dataset_version=manifest.dataset_version,
            sample_count=len(manifest.samples),
        )

    def OpenJob(self, request, context):
        try:
            resp = self.coordinator_service.open_job(
                OpenJobRequest(
                    job_id=request.job_id,
                    dataset_id=request.dataset_id,
                    dataset_version=request.dataset_version,
                    pipeline_id=request.pipeline_id,
                    pipeline_version=request.pipeline_version,
                    epoch=int(request.epoch),
                    rank=int(request.rank),
                    world_size=int(request.world_size),
                    batch_size=int(request.batch_size),
                    drop_last=bool(request.drop_last),
                    shuffle=bool(request.shuffle),
                    seed=int(request.seed),
                    lookahead_batches=int(request.lookahead_batches),
                    metadata=_kv_list_to_dict(request.metadata),
                )
            )
            return batchflow_pb2.OpenJobResponse(
                job_id=resp.job_id,
                next_batch_index=resp.next_batch_index,
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def GetNextBatch(self, request, context):
        try:
            runtime_feedback = None

            # protobuf submessage may always exist, so just read it and construct
            # the internal feedback object
            if hasattr(request, "runtime_feedback"):
                rf = request.runtime_feedback
                runtime_feedback = TrainerRuntimeFeedback(
                    data_bottleneck_percent=float(rf.data_bottleneck_percent),
                    avg_data_time_sec=float(rf.avg_data_time_sec),
                    avg_compute_time_sec=float(rf.avg_compute_time_sec),
                    avg_coordinator_wait_total_time_sec=float(
                        rf.avg_coordinator_wait_total_time_sec
                    ),
                    avg_coordinator_pending_polls=float(rf.avg_coordinator_pending_polls),
                )

            resp = self.coordinator_service.get_next_batch(
                GetNextBatchRequest(
                    job_id=request.job_id,
                    runtime_feedback=runtime_feedback,
                )
            )

            return batchflow_pb2.GetNextBatchResponse(
                batch_handle=_batch_handle_model_to_proto(resp.batch_handle),
                batch_index=resp.batch_index or 0,
                has_batch_index=resp.batch_index is not None,
                done=bool(resp.metadata.get("done", False)) if resp.metadata else False,
                metadata=_dict_to_kv_list(resp.metadata or {}),
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))



    # def GetNextBatch(self, request, context):
    #     try:
    #         resp = self.coordinator_service.get_next_batch(
    #             GetNextBatchRequest(job_id=request.job_id)
    #         )
    #         return batchflow_pb2.GetNextBatchResponse(
    #             batch_handle=_batch_handle_model_to_proto(resp.batch_handle),
    #             batch_index=resp.batch_index or 0,
    #             has_batch_index=resp.batch_index is not None,
    #             done=bool(resp.metadata.get("done", False)) if resp.metadata else False,
    #             metadata=_dict_to_kv_list(resp.metadata or {}),
    #         )
    #     except Exception as exc:
    #         context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def CommitBatch(self, request, context):
        try:
            job = self.coordinator_service.commit_batch(
                CommitBatchRequest(
                    job_id=request.job_id,
                    batch_id=request.batch_id,
                    batch_index=int(request.batch_index),
                )
            )
            return batchflow_pb2.CommitBatchResponse(
                job_id=job.job_id,
                next_batch_index=job.cursor.next_batch_index,
                last_committed_batch_index=job.cursor.last_committed_batch_index,
                last_committed_batch_id=job.cursor.last_committed_batch_id,
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def CloseJob(self, request, context):
        try:
            resp = self.coordinator_service.close_job(
                CloseJobRequest(
                    job_id=request.job_id,
                    reason=request.reason,
                    status=_proto_job_status_to_model(request.status),
                )
            )
            return batchflow_pb2.CloseJobResponse(
                job_id=resp.job_id,
                status=_model_job_status_to_proto(resp.status),
                reason=resp.reason,
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def RegisterWorker(self, request, context):
        try:
            worker = self.coordinator_service.register_worker(
                worker_id=request.worker_id,
                hostname=request.hostname,
                capabilities=list(request.capabilities),
                metadata=_kv_list_to_dict(request.metadata),
            )
            return batchflow_pb2.RegisterWorkerResponse(worker_id=worker.worker_id)
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def HeartbeatWorker(self, request, context):
        try:
            worker = self.coordinator_service.heartbeat_worker(request.worker_id)
            return batchflow_pb2.HeartbeatWorkerResponse(
                worker_id=worker.worker_id,
                last_heartbeat_at_ms=worker.last_heartbeat_at_ms,
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def PollMaterializationTask(self, request, context):
        try:
            task_state = self.coordinator_service.poll_materialization_task(
                PollTaskRequest(worker_id=request.worker_id)
            )
            if task_state is None:
                return batchflow_pb2.PollMaterializationTaskResponse(has_task=False)
            return batchflow_pb2.PollMaterializationTaskResponse(
                has_task=True,
                task=_task_state_model_to_proto(task_state),
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def CompleteMaterializationTask(self, request, context):
        try:
            task_state = self.coordinator_service.complete_materialization_task(
                CompleteTaskRequest(
                    task_id=request.task_id,
                    worker_id=request.worker_id,
                    location=request.location,
                    size_bytes=int(request.size_bytes),
                    storage_class=_proto_storage_class_to_model(request.storage_class),
                    expires_at_ms=int(request.expires_at_ms) if request.expires_at_ms > 0 else None,
                    metadata=_kv_list_to_dict(request.metadata),
                )
            )
            return batchflow_pb2.CompleteMaterializationTaskResponse(
                task_id=task_state.task.task_id,
                batch_id=task_state.task.batch_spec.batch_id,
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def FailMaterializationTask(self, request, context):
        try:
            task_state = self.coordinator_service.fail_materialization_task(
                FailTaskRequest(
                    task_id=request.task_id,
                    worker_id=request.worker_id,
                    reason=request.reason,
                )
            )
            return batchflow_pb2.FailMaterializationTaskResponse(
                task_id=task_state.task.task_id,
                reason=task_state.failure_reason,
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))
    
    


def serve_grpc(coordinator_service: CoordinatorStore, 
               host: str = "127.0.0.1", 
               port: int = 50051,
               max_workers: int = 8) -> grpc.Server:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ],
    )
    batchflow_pb2_grpc.add_CoordinatorServiceServicer_to_server(
        CoordinatorServiceServicer(coordinator_service),
        server,
    )
    server.add_insecure_port(f"{host}:{port}")
    server.start()
    return server