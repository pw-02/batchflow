import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ImageNet-style transforms
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    dataset = torchvision.datasets.ImageFolder(
        root=args.data_dir,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False
    )

    model = torchvision.models.resnet50().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    # Warmup
    for i, (images, targets) in enumerate(loader):
        if i >= args.warmup_steps:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

    torch.cuda.synchronize()

    # Timed region
    start = time.time()
    num_samples = 0

    for i, (images, targets) in enumerate(loader):
        if i >= args.steps:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        num_samples += images.size(0)

    torch.cuda.synchronize()
    end = time.time()

    throughput = num_samples / (end - start)
    print(f"Throughput: {throughput:.2f} samples/sec")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=20)

    args = parser.parse_args()
    main(args)
