import grpc
from google.protobuf.empty_pb2 import Empty
from batchflow.protos import batchflow_pb2 as mbaas_pb2
from batchflow.protos import batchflow_pb2_grpc as mbaas_pb2_grpc


class BFJobClient:
    def __init__(self, grpc_host: str = "localhost", grpc_port: int = 50051):
        """
        Initialize the gRPC channel and stub.
        """
        self.grpc_host = grpc_host
        self.grpc_port = grpc_port
        self.channel = grpc.insecure_channel(f"{grpc_host}:{grpc_port}")
        self.stub = mbaas_pb2_grpc.BatchFlowServiceStub(self.channel)
        self.job_id = None

    def register_job(self, dataset_name: str, training_type: str = "train") -> str:
        """
        Registers a job with the service. Stores job_id internally.
        """
        request = mbaas_pb2.RegisterJobRequest(
            dataset_name=dataset_name,
            training_type=training_type
        )
        response = self.stub.RegisterJob(request)
        self.job_id = response.job_id
        return response.job_id

    def report_batch(self,
                     batch_key: str,
                     gpu_time: float,
                     was_cached: bool = True,
                     evicted_batch_key: str = ""):
        """
        Reports batch completion with timing info.
        Requires that job_id was registered.
        """
        if self.job_id is None:
            raise RuntimeError("Job ID not set. Call register_job first.")

        request = mbaas_pb2.ReportJobUpdateRequest(
            job_id=self.job_id,
            batch_key=batch_key,
            gpu_time=gpu_time,
            was_cached=was_cached,
            evicted_batch_key=evicted_batch_key
        )
        self.stub.ReportJobUpdate(request)

    def end_job(self):
        """
        Signals the end of the job to the service.
        """
        if self.job_id is None:
            raise RuntimeError("Job ID not set. Call register_job first.")

        request = mbaas_pb2.EndJobRequest(job_id=self.job_id)
        self.stub.EndJob(request)

    def close(self):
        """
        Close the gRPC channel.
        """
        self.channel.close()

    
