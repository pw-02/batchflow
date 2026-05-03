from __future__ import annotations

from typing import Any

from batchflow.common.core import (
    Batch,
    BatchHandle,
    Dataset,
    DeliveryMode,
    JobStatus,
    Sample,
    StorageClass,
)
from batchflow.proto import batchflow_pb2


def kv_list_to_dict(items) -> dict[str, str]:
    return {item.key: item.value for item in items}


def dict_to_kv_list(d: dict[str, Any] | None) -> list[batchflow_pb2.KeyValue]:
    if not d:
        return []

    return [
        batchflow_pb2.KeyValue(key=str(key), value=str(value))
        for key, value in d.items()
    ]


def storage_class_from_proto(value: int) -> StorageClass:
    if value == batchflow_pb2.STORAGE_CLASS_REUSABLE:
        return StorageClass.REUSABLE
    if value == batchflow_pb2.STORAGE_CLASS_TRANSIENT:
        return StorageClass.TRANSIENT

    raise ValueError(f"unknown storage class value: {value}")


def storage_class_to_proto(value: StorageClass) -> int:
    if value == StorageClass.REUSABLE:
        return batchflow_pb2.STORAGE_CLASS_REUSABLE
    if value == StorageClass.TRANSIENT:
        return batchflow_pb2.STORAGE_CLASS_TRANSIENT

    return batchflow_pb2.STORAGE_CLASS_UNSPECIFIED


def delivery_mode_to_proto(value: DeliveryMode) -> int:
    if value == DeliveryMode.CACHE:
        return batchflow_pb2.DELIVERY_MODE_CACHE
    if value == DeliveryMode.WORKER:
        return batchflow_pb2.DELIVERY_MODE_WORKER
    if value == DeliveryMode.PENDING:
        return batchflow_pb2.DELIVERY_MODE_PENDING
    if value == DeliveryMode.FAILED:
        return batchflow_pb2.DELIVERY_MODE_FAILED

    return batchflow_pb2.DELIVERY_MODE_UNSPECIFIED


def job_status_from_proto(value: int) -> JobStatus:
    if value == batchflow_pb2.JOB_STATUS_ACTIVE:
        return JobStatus.ACTIVE
    if value == batchflow_pb2.JOB_STATUS_COMPLETED:
        return JobStatus.COMPLETED
    if value == batchflow_pb2.JOB_STATUS_CANCELLED:
        return JobStatus.CANCELLED
    if value == batchflow_pb2.JOB_STATUS_FAILED:
        return JobStatus.FAILED

    return JobStatus.CANCELLED


def job_status_to_proto(value: JobStatus) -> int:
    if value == JobStatus.ACTIVE:
        return batchflow_pb2.JOB_STATUS_ACTIVE
    if value == JobStatus.COMPLETED:
        return batchflow_pb2.JOB_STATUS_COMPLETED
    if value == JobStatus.CANCELLED:
        return batchflow_pb2.JOB_STATUS_CANCELLED
    if value == JobStatus.FAILED:
        return batchflow_pb2.JOB_STATUS_FAILED

    return batchflow_pb2.JOB_STATUS_UNSPECIFIED


def sample_from_proto(pb: batchflow_pb2.Sample) -> Sample:
    return Sample(
        sample_id=pb.sample_id,
        source_uri=pb.source_uri,
        label=int(pb.label) if pb.has_label else None,
        class_name=pb.class_name or None,
        transform_name=pb.transform_name or None,
    )


def sample_to_proto(sample: Sample) -> batchflow_pb2.Sample:
    has_label = sample.label is not None

    return batchflow_pb2.Sample(
        sample_id=sample.sample_id,
        source_uri=sample.source_uri,
        label=int(sample.label) if has_label else 0,
        has_label=has_label,
        class_name=sample.class_name or "",
        transform_name=sample.transform_name or "",
    )


def dataset_from_proto(pb: batchflow_pb2.Dataset) -> Dataset:
    return Dataset(
        dataset_id=pb.dataset_id,
        samples=[sample_from_proto(sample) for sample in pb.samples],
        batch_size=int(pb.batch_size),
        drop_last=bool(pb.drop_last),
        shuffle=bool(pb.shuffle),
        seed=int(pb.seed),
        transform_name=pb.transform_name or None,
        metadata=kv_list_to_dict(pb.metadata),
    )


def batch_handle_to_proto(handle: BatchHandle) -> batchflow_pb2.BatchHandle:
    return batchflow_pb2.BatchHandle(
        batch_id=handle.batch_id,
        cache_key=handle.cache_key,
        delivery_mode=delivery_mode_to_proto(handle.delivery_mode),
        location=handle.location,
        expires_at_ms=handle.expires_at_ms or 0,
        metadata=dict_to_kv_list(handle.metadata),
    )


def batch_to_proto(batch: Batch) -> batchflow_pb2.Batch:
    return batchflow_pb2.Batch(
        batch_id=batch.batch_id,
        dataset_id=batch.dataset_id,
        epoch=batch.epoch,
        batch_index=batch.batch_index,
        batch_size=batch.batch_size,
        samples=[
            sample_to_proto(sample)
            for sample in batch.samples
        ],
        planned_at_ms=batch.planned_at_ms,
        transform_name=batch.transform_name or "",
        metadata=dict_to_kv_list(batch.metadata),
    )

def materialize_batch_task_to_proto(task) -> batchflow_pb2.MaterializeBatchTask:
    return batchflow_pb2.MaterializeBatchTask(
        task_id=task.task_id,
        batch=batch_to_proto(task.batch),
        job_id=task.job_id,
        priority=task.priority,
        storage_class=storage_class_to_proto(task.storage_class),
        created_at_ms=task.created_at_ms,
        not_before_ms=task.not_before_ms,
        metadata=dict_to_kv_list(task.metadata),
    )



def task_state_to_proto(task_state) -> batchflow_pb2.MaterializeBatchTask:
    return materialize_batch_task_to_proto(task_state.task)