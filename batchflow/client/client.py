# batchflow/client/client.py
import grpc
from batchflow.protos import batchflow_pb2 as pb
from batchflow.protos import batchflow_pb2_grpc as pb_grpc
from google.protobuf.json_format import MessageToDict

class BatchFlowClient:
    def __init__(self, server_address: str):
        self.channel = grpc.insecure_channel(server_address)
        self.stub = pb_grpc.BatchFlowServiceStub(self.channel)

    def create_job(self, dataset_name: str) -> str:
        resp = self.stub.JobCreate(pb.CreateJobRequest(
            dataset_name=dataset_name
        ))
        return resp.job.id

    def get_dataset_details(self, dataset_name: str):
        resp = self.stub.GetDatasetDetails(pb.DatasetDetailsRequest(
            dataset_name=dataset_name
        ))
        return MessageToDict(resp.dataset)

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
