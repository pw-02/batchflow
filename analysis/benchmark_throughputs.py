import torch
import torchvision.models as models
import time

def benchmark(model_fn, device="cuda", batch_size=128, num_iters=50):
    model = model_fn().to(device)
    model.train()

    input_data = torch.randn(batch_size, 3, 224, 224, device=device)
    target = torch.randint(1000, (batch_size,), device=device)

    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()

    # Warmup
    for _ in range(10):
        opt.zero_grad()
        loss = criterion(model(input_data), target)
        loss.backward()
        opt.step()

    torch.cuda.synchronize()

    start = time.time()
    for _ in range(num_iters):
        opt.zero_grad()
        loss = criterion(model(input_data), target)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    end = time.time()
    iters_per_sec = num_iters / (end - start)
    return iters_per_sec
if __name__ == "__main__":

    models_to_test = {
        "ResNet-50": models.resnet50,
        "MobileNetV2": models.mobilenet_v2,
        "ResNet-18": models.resnet18,
        "EfficientNet-B0": models.efficientnet_b0,
        "ViT-B_16": models.vit_b_16,
    }

    results = {}
    for model_name, model_fn in models_to_test.items():
        print(f"Benchmarking {model_name}...")
        throughput = benchmark(model_fn)
        results[model_name] = throughput
        print(f"{model_name}: {throughput:.2f} batches/sec")

    print("\nSummary of Throughputs (batches/sec):")
    for model_name, throughput in results.items():
        print(f"{model_name}: {throughput:.2f}")