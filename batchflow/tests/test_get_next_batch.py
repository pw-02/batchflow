import json
import grpc

from batchflow.protos import batchservice_pb2 as pb
from batchflow.protos import batchservice_pb2_grpc as pb_grpc

def test_get_next_batch(server_addr="localhost:50051", job_id="jobA"):
    # 1. Open gRPC channel to the server
    with grpc.insecure_channel(server_addr) as channel:
        # 2. Create a stub (client) for the BatchService
        stub = pb_grpc.BatchServiceStub(channel)
        
        # 3. Prepare the request
        request = pb.NextBatchRequest(job_id=job_id)
        
        # 4. Make the RPC call
        try:
            response = stub.GetNextBatch(request)
            if response.batch:
                batch_id = response.batch.batch_id
                is_cached = response.batch.is_cached
                cache_on_miss = response.cache_on_miss
                samples = response.batch.samples
                sample_as_tuples = [tuple(x) for x in samples]
                return batch_id
            else:
                message = response.error_message
                return f"Error: {message}"
        except grpc.RpcError as e:
            print(f"gRPC error: {e}")

if __name__ == "__main__":

    for i in range(500):
        # print(f"Iteration {i+1}")
        # 5. Call the function to get the next batch
        response = test_get_next_batch()
        print(f"{response}")
