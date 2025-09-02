import grpc
import torch
import io
import lz4.frame

from batchflow.protos import worker_pb2, worker_pb2_grpc


def deserialize_batch(blob: bytes, compression="lz4"):
    """Decompress and deserialize batch (inputs, labels)."""
    if compression == "lz4":
        blob = lz4.frame.decompress(blob)
    with io.BytesIO(blob) as buffer:
        return torch.load(buffer, map_location="cpu")


def fetch_batch(worker_addr: str, batch_id: str, job_id: str):
    channel = grpc.insecure_channel(worker_addr)
    stub = worker_pb2_grpc.WorkerServiceStub(channel)

    # Wrap batch_id in a Batch message
    batch_msg = worker_pb2.Batch(batch_id=batch_id)

    # Request with dummy settings (use_compression=True to match service defaults)
    request = worker_pb2.BatchRequest(
        batch=batch_msg,
        transform_pipeline="{}",   # empty/no-op transform pipeline
        dataset_prefix="dummy-dataset",
        job_id=job_id,
        use_compression=True,
    )

    blob = b""
    compression = None

    for chunk in stub.StreamBatch(request):
        blob += chunk.tensor_chunk
        if chunk.compression:  # first chunk carries compression info
            compression = chunk.compression

    inputs, labels = deserialize_batch(blob, compression=compression)
    print(f"[Trainer {job_id}] Got inputs {inputs.shape}, labels {labels.shape}")
    return inputs, labels


if __name__ == "__main__":
    fetch_batch("localhost:50051", batch_id="42", job_id="jobA")
