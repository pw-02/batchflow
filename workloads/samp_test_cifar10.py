import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import random
from tqdm import tqdm
import csv
import os

# Configuration
batch_size = 128
epochs = 60
learning_rate = 0.001
patience = 3
improvement_threshold = 0.1  # % improvement to reset patience

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data preparation
transform_val = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
])

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
valset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_val)

# Utilities
class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = self.avg = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def accuracy(output, target, topk=(1, 5)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(100.0 * correct_k / batch_size)
    return res

def train_one_epoch(model, optimizer, scheduler, trainloader, epoch, skip_fraction):
    model.train()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    skipped = 0

    total_batches = len(trainloader)
    num_to_skip = int(skip_fraction * total_batches)

    random.seed(epoch + 42)
    skip_indices = set(random.sample(range(total_batches), num_to_skip))

    for batch_idx, (inputs, labels) in enumerate(tqdm(trainloader, desc=f"[Train] Epoch {epoch}")):
        if batch_idx in skip_indices:
            skipped += 1
            continue

        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        optimizer.step()

        prec1, prec5 = accuracy(outputs, labels, topk=(1, 5))
        losses.update(loss.item(), inputs.size(0))
        top1.update(prec1.item(), inputs.size(0))
        top5.update(prec5.item(), inputs.size(0))

    scheduler.step()
    print(f"Train Epoch {epoch}: Loss {losses.avg:.4f}, Top-1 Acc {top1.avg:.2f}%, Top-5 Acc {top5.avg:.2f}%, Skipped: {skipped}")
    return losses.avg, top1.avg, top5.avg, skipped

def validate(model, valloader, epoch):
    model.eval()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    with torch.no_grad():
        for inputs, labels in tqdm(valloader, desc=f"[Val] Epoch {epoch}"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)

            prec1, prec5 = accuracy(outputs, labels, topk=(1, 5))
            losses.update(loss.item(), inputs.size(0))
            top1.update(prec1.item(), inputs.size(0))
            top5.update(prec5.item(), inputs.size(0))

    print(f"Validation Epoch {epoch}: Loss {losses.avg:.4f}, Top-1 Acc {top1.avg:.2f}%, Top-5 Acc {top5.avg:.2f}%")
    return losses.avg, top1.avg, top5.avg

# Main training loop
if __name__ == '__main__':
    skip_fractions = [0.0, 0.75, 0.5, 0.25]

    for skip_fraction in skip_fractions:
        print(f"\n===== Training with skip_fraction = {skip_fraction} =====")
        log_file = f"training_log_skip_{int(skip_fraction * 100)}.csv"

        # Initialize model, optimizer, scheduler
        model = torchvision.models.resnet18(num_classes=10).to(device)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
        valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=2)

        best_val_acc = 0
        no_improve_epochs = 0

        # CSV logging setup
        log_fields = ["epoch", "train_loss", "train_top1", "train_top5",
                      "val_loss", "val_top1", "val_top5", "skipped_batches"]
        if not os.path.exists(log_file):
            with open(log_file, mode='w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=log_fields)
                writer.writeheader()

        for epoch in range(1, epochs + 1):
            train_loss, train_top1, train_top5, skipped = train_one_epoch(model, optimizer, scheduler, trainloader, epoch, skip_fraction)
            val_loss, val_top1, val_top5 = validate(model, valloader, epoch)

            with open(log_file, mode='a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=log_fields)
                writer.writerow({
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "train_top1": round(train_top1, 2),
                    "train_top5": round(train_top5, 2),
                    "val_loss": round(val_loss, 4),
                    "val_top1": round(val_top1, 2),
                    "val_top5": round(val_top5, 2),
                    "skipped_batches": skipped
                })

            best_val_acc = max(best_val_acc, val_top1)
