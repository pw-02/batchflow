# batchflow/client/client.py
import grpc
from batchflow.protos import batchflow_pb2 as pb
from batchflow.protos import batchflow_pb2_grpc as pb_grpc

class BatchFlowClient:
    def __init__(self, server_address: str):
        self.channel = grpc.insecure_channel(server_address)
        self.stub = pb_grpc.BatchFlowServiceStub(self.channel)

    def create_job(self, job_name: str, dataset_name: str) -> str:
        resp = self.stub.JobCreate(pb.CreateJobRequest(
            job_name=job_name, dataset_name=dataset_name
        ))
        return resp.job.id

    def attach_job(self, job_name: str, worker_id: str) -> str:
        resp = self.stub.JobAttach(pb.JobAttachRequest(job_name=job_name, worker_id=worker_id))
        return resp.job_id

    def next_batch(self, job_id: str) -> pb.JobNextBatchResponse:
        return self.stub.JobNextBatch(pb.JobNextBatchRequest(job_id=job_id))

    def acknowledge_batch(self, job_id: str, batch_id: str):
        self.stub.JobAcknowledgeBatch(pb.JobAcknowledgeBatchRequest(job_id=job_id, batch_id=batch_id))

    def report_metrics(self, job_id: str, data_stall: float, gpu_time: float):
        self.stub.JobReportMetrics(pb.JobReportMetricsRequest(
            job_id=job_id,
            data_stall_with_cache_miss=data_stall,
            data_stall_with_cache_hit=0.0,
            gpu_time=gpu_time,
        ))

    def end_job(self, job_id: str):
        self.stub.JobEnded(pb.JobEndedRequest(job_id=job_id))

    def close(self):
        self.channel.close()
