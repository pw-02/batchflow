from torch import Tensor, cuda, cat

if cuda.is_available():
    print("CUDA is available. Using CUDA tensors.")
else:
    print("CUDA is not available. Using CPU tensors.")