import time
from pyparsing import Optional
import torch
from batchflow.protos import batchflow_pb2 as mbaas_pb2
from batchflow.protos import batchflow_pb2_grpc as mbaas_pb2_grpc
from batchflow.protos import worker_pb2 as worker_pb2
from batchflow.protos import worker_pb2_grpc as worker_pb2_grpc 

import io, lz4.frame
import grpc
from torch.utils.data import IterableDataset, get_worker_info
from dataclasses import dataclass
from grpc import RpcError
from google.protobuf.empty_pb2 import Empty
import logging
@dataclass
class DataloadMetrics:
    """Timing and cache statistics for a fetched batch."""
    batch_id: str
    cache_polling_time: float #polling the cache because the batch wasn’t there yet
    fetch_time: float
    transform_time: float
    cache_hit: bool
    batch_is_cached: bool
    grpc_overhead: float
    total_time: float

class BatchFlowTorchDataset(IterableDataset):
    def __init__(self, 
                 dispatcher_stub,
                job_id: str, 
                dispatcher_host: str,
                dispatcher_port: int,
                batches_per_epoch: int,
                logger: logging.Logger):

        super().__init__()
        self.dispatcher_stub = dispatcher_stub   # pb_grpc.BatchFlowServiceStub
        self.job_id = job_id
        self.batches_per_epoch = batches_per_epoch
        self.logger: logging.Logger = logger
        self.dispatcher_host = dispatcher_host
        self.dispatcher_port = dispatcher_port
        self._channel = None
        self._stub = None
    
    @property
    def stub(self):
        if self._stub is None:
            # create channel lazily in worker process
            self._channel = grpc.insecure_channel(f"{self.dispatcher_host}:{self.dispatcher_port}")
            self._stub = mbaas_pb2_grpc.BatchFlowServiceStub(self._channel)
        return self._stub
    
    
    def _close_grpc_channel(self):
         self._channel.close()

    def _test_grpc_connection(self):
        try:
            response = self._stub.Ping(Empty())
            return response.message == "pong"
        except grpc.RpcError as e:
            self.logger.error(f"gRPC connection failed: {e}")
            return False

    def _request_next_batch_metadata(self):
        request = mbaas_pb2.NextBatchRequest(job_id=self.job_id)
        try:
            response = self.stub.GetNextBatch(request)
        except RpcError as e:
            # Handle only "UNAVAILABLE" / broken socket
            if e.code() == grpc.StatusCode.UNAVAILABLE:
                # Log it for debugging
                self.logger.warning(
                    f"[{self.job_id}] gRPC channel unavailable in worker, recreating stub..."
                )
                # Recreate channel + stub in *this* process
                self._channel = grpc.insecure_channel(f"{self.grpc_host}:{self.grpc_port}")
                self._stub = mbaas_pb2_grpc.BatchFlowServiceStub(self._channel)

                # Retry once
                response = self._stub.GetNextBatch(request)
            else:
                # re-raise if it’s some other gRPC error
                raise
        
        return response.batch_id, response.worker_address
    
    def _notify_batch_consumed(self, batch_id, worker_address):
        request = mbaas_pb2.NotifyBatchConsumedRequest(job_id=self.job_id, 
                                                       batch_id=batch_id, 
                                                       worker_address=worker_address)
        self.stub.NotifyBatchConsumed(request)

    def _deserialize_batch(self, blob, compression="lz4"):
        if compression == "lz4":
            blob = lz4.frame.decompress(blob)
        with io.BytesIO(blob) as buffer:
            return torch.load(buffer, map_location="cpu")
    
    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self):
        iter_start = time.perf_counter()
        worker_info = get_worker_info()
        if worker_info is None:
            start, end = 0, self.batches_per_epoch
        else:
            per_worker = self.batches_per_epoch // worker_info.num_workers
            start = worker_info.id * per_worker
            end = (start + per_worker if worker_info.id != worker_info.num_workers - 1
                   else self.batches_per_epoch)
        
        for _ in range(start, end):


            batch_id, worker_address = self._request_next_batch_metadata()
            worker_addr = f"{worker_address}"

            # 2. Connect to worker and stream batch
            channel = grpc.insecure_channel(worker_addr)
            worker_stub = worker_pb2_grpc.WorkerServiceStub(channel)
                
            req = worker_pb2.BatchRequest(
                batch=worker_pb2.Batch(batch_id=batch_id),
                dataset_prefix="",  # dispatcher already knows dataset
                job_id=self.job_id,
            )

            blob = b""
            for chunk in worker_stub.StreamBatch(req):
                blob += chunk.tensor_chunk

            inputs, labels = self._deserialize_batch(blob, compression="lz4")
            metrics = DataloadMetrics(
                batch_id=batch_id,
                fetch_time=0,
                transform_time=0,
                cache_hit=False,
                grpc_overhead=0,
                total_time=0,
                batch_is_cached=False,
                cache_polling_time=0,
            )
            yield (inputs, labels), metrics


        # while True:
        #     # 1. Ask dispatcher for next batch assignment
        #     resp = self.dispatcher_stub.GetNextBatch(
        #         batchflow_pb2.NextBatchRequest(job_id=self.job_id)
        #     )

        #     if resp.error_message or not resp.batch_id:
        #         self.logger.info(f"No more batches for job {self.job_id}")
        #         break

        #     worker_addr = f"{resp.worker_host}:{resp.worker_port}"

        #     # 2. Connect to worker and stream batch
        #     channel = grpc.insecure_channel(worker_addr)
        #     worker_stub = worker_pb2_grpc.WorkerServiceStub(channel)
    
        #     req = worker_pb2.BatchRequest(
        #         batch=worker_pb2.Batch(batch_id=resp.batch_id),
        #         dataset_prefix="",  # dispatcher already knows dataset
        #         job_id=self.job_id,
        #     )

        #     blob = b""
        #     for chunk in worker_stub.StreamBatch(req):
        #         blob += chunk.tensor_chunk

        #     inputs, labels = self._deserialize_batch(blob, compression="lz4")

        #     yield inputs, labels
