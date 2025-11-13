# batchflow/client/client.py
import grpc
from google.protobuf.json_format import MessageToDict
from batchflow.protos import batchflow_pb2 as pb
from batchflow.protos import batchflow_pb2_grpc as pb_grpc


class BatchFlowClient:
    def __init__(self, server_address: str):
        self.channel = grpc.insecure_channel(server_address)
        self.stub = pb_grpc.BatchFlowServiceStub(self.channel)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def create_job(self, dataset_name: str) -> str:
        resp = self.stub.JobCreate(pb.CreateJobRequest(dataset_name=dataset_name))
        return resp.job.id

    def get_dataset_details(self, dataset_name: str):
        resp = self.stub.GetDatasetDetails(pb.DatasetDetailsRequest(dataset_name=dataset_name))
        return MessageToDict(resp.dataset)

    def job_next_batch(self, job_id: str) -> pb.JobNextBatchResponse:
        """Fetch the next batch, returning the full response."""
        resp = self.stub.JobNextBatch(pb.JobNextBatchRequest(job_id=job_id))
        # Optionally attach a human-readable cache status
        if hasattr(resp, "batch") and hasattr(resp.batch, "cache_status"):
            try:
                resp.batch.cache_status = self._enum_name(
                    pb.BatchCacheStatus, resp.batch.cache_status
                )
            except Exception:
                resp.batch.cache_status = "UNKNOWN"
        return resp
    
    def worker_next_batch(self, worker_id: str) -> pb.WorkerNextBatchResponse:
        """Fetch the next batch for a worker, returning the full response."""
        resp = self.stub.WorkerNextBatch(pb.WorkerNextBatchRequest(worker_id=worker_id))
        # Optionally attach a human-readable cache status
        if hasattr(resp, "batch") and hasattr(resp.batch, "cache_status"):
            try:
                resp.batch.cache_status = self._enum_name(
                    pb.BatchCacheStatus, resp.batch.cache_status
                )
            except Exception:
                resp.batch.cache_status = "UNKNOWN"
        return resp

    def job_acknowledge_batch(self, job_id: str, batch_id: str, batch_is_cached: bool):
        self.stub.JobAcknowledgeBatch(
            pb.JobAcknowledgeBatchRequest(
                job_id=job_id, 
                batch_id=batch_id,
                batch_is_cached=batch_is_cached
            )
        )
    
    def worker_acknowledge_batch(self, worker_id: str, batch_id: str, batch_is_cached: bool, was_cache_hit: bool, batch_creation_time: float):
        self.stub.WorkerAcknowledgeBatch(
            pb.WorkerAcknowledgeBatchRequest(
                worker_id=worker_id, 
                batch_id=batch_id,
                batch_is_cached=batch_is_cached,
                was_cache_hit=was_cache_hit,
                batch_creation_time=batch_creation_time
            )
        )

    def report_metrics(self, 
                       job_id: str, 
                       gpu_time: float, 
                       data_stall_time: float,
                       was_cache_hit: bool):
        self.stub.JobReportMetrics(
            pb.JobReportMetricsRequest(
                job_id=job_id,
                gpu_time=gpu_time,
                data_stall_time=data_stall_time,
                was_cache_hit=was_cache_hit,
            )
        )

    def end_job(self, job_id: str):
        self.stub.JobEnded(pb.JobEndedRequest(job_id=job_id))

    def close(self):
        self.channel.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _enum_name(enum_cls, value: int) -> str:
        """Safely resolve a protobuf enum value → name string."""
        try:
            return enum_cls.Name(value)
        except Exception:
            return f"UNKNOWN({value})"
