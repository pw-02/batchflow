import json
import grpc
from google.protobuf.empty_pb2 import Empty
from batchflow.client.batchflow_torch import BatchFlowTorchDataset
from batchflow.protos import batchflow_pb2 as mbaas_pb2
from batchflow.protos import batchflow_pb2_grpc as mbaas_pb2_grpc


class BatchFlowClient:
    def __init__(self, 
                 dispatcher_host: str = "localhost", 
                 dispatcher_port: int = 50051):
    
        """
        Initialize the gRPC channel and stub.
        """
        self.dispatcher_host = dispatcher_host
        self.dispatcher_port = dispatcher_port
        self.channel = grpc.insecure_channel(f"{dispatcher_host}:{dispatcher_port}")
        self.dispatcher_stub = mbaas_pb2_grpc.BatchFlowServiceStub(self.channel)
        self.job_id = None
        self.register_job()

    def register_job(self) -> str:
        """
        Registers a job with the service. Stores job_id internally.
        """
        response = self.dispatcher_stub.RegisterJob(Empty())
        self.job_id = response.job_id


    def end_job(self):
        """
        Signals the end of the job to the service.
        """
        if self.job_id is None:
            raise RuntimeError("Job ID not set. Call register_job first.")

        request = mbaas_pb2.EndJobRequest(job_id=self.job_id)
        self.dispatcher_stub.EndJob(request)

    def close(self):
        """
        Close the gRPC channel.
        """
        self.channel.close()
    
    def get_dataset_info(self):
        response = self.dispatcher_stub.GetDatasetInfo(Empty())
        return response

    def make_torch_dataset(self, use_cache):

        dataset_info = self.get_dataset_info()
        cache_host = dataset_info.cache_host if use_cache else None
        cache_port = dataset_info.cache_port if use_cache else None
        batches_per_epoch = dataset_info.num_batches
        transform_dict = json.loads(dataset_info.pipeline_json)
        dataset_path = dataset_info.location
        use_compression = dataset_info.use_compression

        torch_dataset = BatchFlowTorchDataset(
            job_id=self.job_id,
            dataset_path=dataset_path,
            grpc_host=self.grpc_host,
            grpc_port=self.grpc_port,
            cache_host=cache_host,
            cache_port=cache_port,
            use_compression=use_compression,
            transform_dict=transform_dict,
            batches_per_epoch=batches_per_epoch
        )

        return torch_dataset
    
    def report_training_metrics(
            self,
            wait_for_data_time: float,
            gpu_processing_time: float,
    ):
        """
        Reports training metrics for a completed batch.
        Requires that job_id was registered.
        """
        if self.job_id is None:
            raise RuntimeError("Job ID not set. Call register_job first.")

        request = mbaas_pb2.ReportTrainingMetricsRequest(
            job_id=self.job_id,
            gpu_processing_time=gpu_processing_time[0],
            wait_for_data_time=wait_for_data_time[0]
        )
        self.dispatcher_stub.ReportTrainingMetrics(request)
