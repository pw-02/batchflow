import grpc
from batchflow.core.batch import BatchCacheStatus, Batch
from batchflow.protos import worker_pb2, worker_pb2_grpc

# batchflow/core/worker_client.py
import grpc


class WorkerClient:
    def __init__(self, host: str, port: int, num_workers: int):
        self.address = f"{host}:{port}"
        self.channel = grpc.insecure_channel(self.address)
        self.stub = worker_pb2_grpc.WorkerServiceStub(self.channel)

        # slot management
        self.total_slots = num_workers
        self.used_slots = 0

    # ----- Slot management -----

    def stream_batch(
        self, batch, dataset_prefix: str, job_id: str,
        transform_pipeline: str = "", use_compression: bool = True
    ):
        """
        batch: worker_pb2.Batch
        transform_pipeline: JSON string or config
        job_id: trainer/job identifier
        """
        req = worker_pb2.BatchRequest(
            batch=batch,
            dataset_prefix=dataset_prefix,
            job_id=job_id,
            transform_pipeline=transform_pipeline,
            use_compression=use_compression,
        )
        return self.stub.StreamBatch(req)

