import torch
import numpy as np
import time
import io
import json
import lz4.frame

# --------------------------
# Method 1: torch.save / torch.load
# --------------------------
def torch_serialize(inputs, labels, compress=False):
    with io.BytesIO() as buffer:
        torch.save((inputs, labels), buffer)
        data = buffer.getvalue()
    return lz4.frame.compress(data) if compress else data

def torch_deserialize(data, compress=False):
    raw = lz4.frame.decompress(data) if compress else data
    with io.BytesIO(raw) as buffer:
        return torch.load(buffer)

# --------------------------
# Method 2: numpy.tobytes + metadata + torch.frombuffer
# --------------------------
def numpy_serialize(inputs, labels, compress=False):
    inputs_np = inputs.detach().cpu().contiguous().numpy()
    labels_np = labels.detach().cpu().contiguous().numpy()

    meta = {
        "inputs_shape": inputs_np.shape,
        "inputs_dtype": str(inputs_np.dtype),
        "labels_shape": labels_np.shape,
        "labels_dtype": str(labels_np.dtype),
    }
    meta_bytes = json.dumps(meta).encode("utf-8")

    payload = meta_bytes + b"\n" + inputs_np.tobytes() + labels_np.tobytes()
    return lz4.frame.compress(payload) if compress else payload

def numpy_deserialize(data, compress=False):
    raw = lz4.frame.decompress(data) if compress else data
    meta_str, blob = raw.split(b"\n", 1)
    meta = json.loads(meta_str.decode("utf-8"))

    # Figure out byte sizes
    inputs_size = np.prod(meta["inputs_shape"]) * np.dtype(meta["inputs_dtype"]).itemsize
    inputs_blob = memoryview(blob[:inputs_size])
    labels_blob = memoryview(blob[inputs_size:])

    # Zero-copy torch.frombuffer
    inputs = torch.frombuffer(inputs_blob, 
                              dtype=getattr(torch, meta["inputs_dtype"])) \
                  .reshape(meta["inputs_shape"])
    labels = torch.frombuffer(labels_blob, 
                              dtype=getattr(torch, meta["labels_dtype"])) \
                  .reshape(meta["labels_shape"])

    return inputs, labels

# --------------------------
# Benchmark runner
# --------------------------
def benchmark(method_name, serialize, deserialize, inputs, labels, iters=50, compress=False):
    # Warmup
    blob = serialize(inputs, labels, compress=compress)
    _ = deserialize(blob, compress=compress)

    # Serialize benchmark
    t0 = time.time()
    for _ in range(iters):
        blob = serialize(inputs, labels, compress=compress)
    t_ser = (time.time() - t0) / iters

    # Deserialize benchmark
    t0 = time.time()
    for _ in range(iters):
        _ = deserialize(blob, compress=compress)
    t_des = (time.time() - t0) / iters

    print(f"{method_name:20s} | Serialize: {t_ser*1e3:.2f} ms | Deserialize: {t_des*1e3:.2f} ms | Size: {len(blob)/1e3:.1f} KB")

# --------------------------
# Run experiment
# --------------------------
if __name__ == "__main__":
    # Example: batch of 128 images (3x224x224), labels
    inputs = torch.randn(128, 3, 224, 224, dtype=torch.float32)
    labels = torch.randint(0, 1000, (128,), dtype=torch.int64)

    print("Benchmarking without compression:")
    benchmark("Torch (pickle)", torch_serialize, torch_deserialize, inputs, labels, compress=False)
    benchmark("Numpy (tobytes)", numpy_serialize, numpy_deserialize, inputs, labels, compress=False)

    print("\nBenchmarking with LZ4 compression:")
    benchmark("Torch (pickle)", torch_serialize, torch_deserialize, inputs, labels, compress=True)
    benchmark("Numpy (tobytes)", numpy_serialize, numpy_deserialize, inputs, labels, compress=True)
