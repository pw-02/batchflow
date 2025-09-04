import grpc
from batchflow.core.batch import BatchCacheStatus, Batch
from batchflow.protos import worker_pb2, worker_pb2_grpc

# batchflow/core/worker_client.py
import grpc
from batchflow.protos import worker_pb2, worker_pb2_grpc


class WorkerClient:
    def __init__(self, host: str, port: int, num_workers: int):
        self.address = f"{host}:{port}"
        self.channel = grpc.insecure_channel(self.address)
        self.stub = worker_pb2_grpc.WorkerServiceStub(self.channel)

        # slot management
        self.total_slots = num_workers
        self.used_slots = 0

    # ----- Slot management -----
    @property
    def free_slots(self) -> int:
        return self.total_slots - self.used_slots

    def has_capacity(self, for_training: bool = False) -> bool:
        """
        Training can use all slots.
        Prefetch must leave at least 1 slot free.
        """
        if for_training:
            return self.used_slots < self.total_slots
        else:
            return self.used_slots < (self.total_slots - 1)

    def assign_slot(self, for_training: bool = False) -> bool:
        """Reserve a slot if available."""
        if self.has_capacity(for_training=for_training):
            self.used_slots += 1
            return True
        return False

    def release_slot(self) -> None:
        """Free a previously reserved slot."""
        if self.used_slots > 0:
            self.used_slots -= 1

    

    def _cache_status_to_proto(self, status: BatchCacheStatus) -> worker_pb2.CacheStatus:
        if status == BatchCacheStatus.CACHED:
            return worker_pb2.CACHED
        elif status == BatchCacheStatus.IN_PROGRESS:
            return worker_pb2.IN_PROGRESS
        elif status == BatchCacheStatus.NOT_CACHED:
            return worker_pb2.NOT_CACHED
        else:
            return worker_pb2.UNKNOWN

    def _batch_to_proto(self, batch: Batch, transform_pipeline: str) -> worker_pb2.Batch:
        """Convert internal Batch object -> gRPC proto Batch."""
        return worker_pb2.Batch(
            batch_id=batch.batch_id,
            samples=[
                worker_pb2.Sample(uri=s[0], label=str(s[1]))
                for s in batch.samples
            ],
            transform_pipeline=transform_pipeline or "",
            cache_status=self._cache_status_to_proto(batch.cache_status)
            )
    
    def prefetch_batch(self,
                             batch: Batch,
                             dataset_prefix: str,
                             transform_pipeline: str = "",
                             use_compression: bool = True,
                             use_async: bool = False):
        
        req = worker_pb2.PrefetchBatchRequest(
            batch=self._batch_to_proto(batch, transform_pipeline),
            dataset_prefix=dataset_prefix,
            use_compression=use_compression,
        )
        if use_async:
            response = self.stub.PrefetchBatchAsync(req)
        else:
            response = self.stub.PrefetchBatchSync(req)
        return response


    def prepare_batch_for_job(
                        self, 
                        batch: Batch,
                        transform_pipeline: str, 
                        job_id: str,
                        dataset_prefix: str,
                        use_compression: bool = True, 
                        cache_on_miss: bool = False,
                        use_async: bool = False):

        req = worker_pb2.PrepareBatchForJobRequest(
            batch=self._batch_to_proto(batch, transform_pipeline),
            job_id=job_id,
            dataset_prefix=dataset_prefix,
            use_compression=use_compression,
            cache_on_miss=cache_on_miss
        )
        if use_async:
            response = self.stub.PrepareBatchForJobAsync(req)
        else:
            response = self.stub.PrepareBatchForJobSync(req)
        return response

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

