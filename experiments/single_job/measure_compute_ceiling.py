from __future__ import annotations

import argparse
import csv
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torchvision import models

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable


@dataclass(frozen=True)
class CeilingResult:
    mode: str
    model_name: str
    batch_size: int
    image_size: int
    num_classes: int
    warmup_steps: int
    measured_steps: int
    total_time_sec: float
    avg_step_time_sec: float
    median_step_time_sec: float
    p95_step_time_sec: float
    samples_per_sec: float
    batches_per_sec: float
    device: str
    use_amp: bool
    run_id: str
    run_timestamp: str


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = max(0, min(len(values) - 1, int(round((len(values) - 1) * q))))
    return float(values[idx])


def append_summary_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[dict] = []
    existing_fieldnames: list[str] = []

    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fieldnames = list(reader.fieldnames or [])
            existing_rows = [dict(r) for r in reader]

    new_fieldnames = list(existing_fieldnames)
    for row in rows:
        for key in row.keys():
            if key not in new_fieldnames:
                new_fieldnames.append(key)

    all_rows = existing_rows + rows

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=new_fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)


def build_model(model_name: str, num_classes: int) -> nn.Module:
    if model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        if isinstance(model.classifier, nn.Sequential):
            last = model.classifier[-1]
            model.classifier[-1] = nn.Linear(last.in_features, num_classes)
        else:
            raise ValueError("unexpected classifier layout for mobilenet_v3_small")
        return model

    if model_name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        if isinstance(model.classifier, nn.Sequential):
            last = model.classifier[-1]
            model.classifier[-1] = nn.Linear(last.in_features, num_classes)
        else:
            raise ValueError("unexpected classifier layout for mobilenet_v3_large")
        return model

    if model_name == "vgg16":
        model = models.vgg16(weights=None)
        if isinstance(model.classifier, nn.Sequential):
            last = model.classifier[-1]
            model.classifier[-1] = nn.Linear(last.in_features, num_classes)
        else:
            raise ValueError("unexpected classifier layout for vgg16")
        return model

    raise ValueError(f"unsupported model_name={model_name}")


def make_host_batch(
    *,
    batch_size: int,
    channels: int,
    image_size: int,
    num_classes: int,
    pin_memory: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    images = torch.randn(
        batch_size,
        channels,
        image_size,
        image_size,
        dtype=torch.float32,
    )
    labels = torch.randint(
        low=0,
        high=num_classes,
        size=(batch_size,),
        dtype=torch.long,
    )
    if pin_memory:
        images = images.pin_memory()
        labels = labels.pin_memory()
    return images, labels


def run_device_ceiling(
    *,
    model_name: str,
    batch_size: int,
    image_size: int,
    num_classes: int,
    warmup_steps: int,
    measured_steps: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    run_id: str,
    run_timestamp: str,
) -> CeilingResult:
    model = build_model(model_name, num_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        device="cuda",
        enabled=use_amp,
    )

    model.train()

    images = torch.randn(
        batch_size,
        3,
        image_size,
        image_size,
        device=device,
        dtype=torch.float32,
    )
    labels = torch.randint(
        low=0,
        high=num_classes,
        size=(batch_size,),
        device=device,
        dtype=torch.long,
    )

    warmup_bar = tqdm(
        range(warmup_steps),
        desc="warmup(device)",
        leave=False,
    )
    for _ in warmup_bar:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize()

    step_times: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()

    measure_bar = tqdm(
        range(measured_steps),
        desc="measure(device)",
        leave=False,
    )
    for _ in measure_bar:
        step_start = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize()

        step_time = time.perf_counter() - step_start
        step_times.append(step_time)

        measure_bar.set_postfix(
            step_ms=f"{step_time * 1000.0:.1f}",
            sps=f"{batch_size / max(step_time, 1e-12):.1f}",
        )

    total_time_sec = time.perf_counter() - t0

    return CeilingResult(
        mode="device_ceiling",
        model_name=model_name,
        batch_size=batch_size,
        image_size=image_size,
        num_classes=num_classes,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        total_time_sec=total_time_sec,
        avg_step_time_sec=statistics.mean(step_times),
        median_step_time_sec=statistics.median(step_times),
        p95_step_time_sec=percentile(step_times, 0.95),
        samples_per_sec=(batch_size * measured_steps) / total_time_sec,
        batches_per_sec=measured_steps / total_time_sec,
        device=str(device),
        use_amp=use_amp,
        run_id=run_id,
        run_timestamp=run_timestamp,
    )


def run_host_memory_ceiling(
    *,
    model_name: str,
    batch_size: int,
    image_size: int,
    num_classes: int,
    warmup_steps: int,
    measured_steps: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    run_id: str,
    run_timestamp: str,
) -> CeilingResult:
    model = build_model(model_name, num_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        device="cuda",
        enabled=use_amp,
    )

    model.train()

    host_images, host_labels = make_host_batch(
        batch_size=batch_size,
        channels=3,
        image_size=image_size,
        num_classes=num_classes,
        pin_memory=(device.type == "cuda"),
    )

    warmup_bar = tqdm(
        range(warmup_steps),
        desc="warmup(host)",
        leave=False,
    )
    for _ in warmup_bar:
        images = host_images.to(device, non_blocking=(device.type == "cuda"))
        labels = host_labels.to(device, non_blocking=(device.type == "cuda"))

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize()

    step_times: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()

    measure_bar = tqdm(
        range(measured_steps),
        desc="measure(host)",
        leave=False,
    )
    for _ in measure_bar:
        step_start = time.perf_counter()

        images = host_images.to(device, non_blocking=(device.type == "cuda"))
        labels = host_labels.to(device, non_blocking=(device.type == "cuda"))

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize()

        step_time = time.perf_counter() - step_start
        step_times.append(step_time)

        measure_bar.set_postfix(
            step_ms=f"{step_time * 1000.0:.1f}",
            sps=f"{batch_size / max(step_time, 1e-12):.1f}",
        )

    total_time_sec = time.perf_counter() - t0

    return CeilingResult(
        mode="host_memory_ceiling",
        model_name=model_name,
        batch_size=batch_size,
        image_size=image_size,
        num_classes=num_classes,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        total_time_sec=total_time_sec,
        avg_step_time_sec=statistics.mean(step_times),
        median_step_time_sec=statistics.median(step_times),
        p95_step_time_sec=percentile(step_times, 0.95),
        samples_per_sec=(batch_size * measured_steps) / total_time_sec,
        batches_per_sec=measured_steps / total_time_sec,
        device=str(device),
        use_amp=use_amp,
        run_id=run_id,
        run_timestamp=run_timestamp,
    )


def print_result(result: CeilingResult) -> None:
    print(f"\n=== {result.mode} ===")
    print(f"model_name:           {result.model_name}")
    print(f"batch_size:           {result.batch_size}")
    print(f"image_size:           {result.image_size}")
    print(f"warmup_steps:         {result.warmup_steps}")
    print(f"measured_steps:       {result.measured_steps}")
    print(f"total_time_sec:       {result.total_time_sec:.4f}")
    print(f"avg_step_time_sec:    {result.avg_step_time_sec:.6f}")
    print(f"median_step_time_sec: {result.median_step_time_sec:.6f}")
    print(f"p95_step_time_sec:    {result.p95_step_time_sec:.6f}")
    print(f"batches_per_sec:      {result.batches_per_sec:.3f}")
    print(f"samples_per_sec:      {result.samples_per_sec:.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        choices=[
            "resnet18",
            "resnet50",
            "mobilenet_v3_small",
            "mobilenet_v3_large",
            "vgg16",
        ],
        help="Single model name",
    )

    parser.add_argument(
        "--models",
        type=str,
        default="resnet18,mobilenet_v3_small,resnet50,mobilenet_v3_large,vgg16",
        help="Comma-separated list of models. Example: --models resnet18,mobilenet_v3_small",
    )   

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measured-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--summary-csv",
        type=str,
        default="results/compute_ceiling/all_summary_rows.csv",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    if args.models is not None:
        model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    elif args.model_name is not None:
        model_names = [args.model_name]
    else:
        model_names = ["resnet18"]

    use_amp = not args.no_amp and device.type == "cuda"

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    print(f"device:     {device}")
    print(f"use_amp:    {use_amp}")
    print(f"batch_size: {args.batch_size}")
    print(f"models:     {', '.join(model_names)}")

    all_rows: list[dict] = []

    for model_name in model_names:
        print("\n" + "=" * 60)
        print(f"Running model: {model_name}")
        print("=" * 60)

        device_result = run_device_ceiling(
            model_name=model_name,
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_classes=args.num_classes,
            warmup_steps=args.warmup_steps,
            measured_steps=args.measured_steps,
            lr=args.lr,
            device=device,
            use_amp=use_amp,
            run_id=run_id,
            run_timestamp=run_timestamp,
        )
        print_result(device_result)

        host_result = run_host_memory_ceiling(
            model_name=model_name,
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_classes=args.num_classes,
            warmup_steps=args.warmup_steps,
            measured_steps=args.measured_steps,
            lr=args.lr,
            device=device,
            use_amp=use_amp,
            run_id=run_id,
            run_timestamp=run_timestamp,
        )
        print_result(host_result)

        device_row = asdict(device_result)
        host_row = asdict(host_result)

        device_sps = device_result.samples_per_sec
        host_sps = host_result.samples_per_sec

        ratio_row = {
            "mode": "ceiling_ratio_summary",
            "model_name": model_name,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "num_classes": args.num_classes,
            "device": str(device),
            "use_amp": use_amp,
            "run_id": run_id,
            "run_timestamp": run_timestamp,
            "host_over_device_ratio": (
                host_sps / device_sps if device_sps > 0 else 0.0
            ),
        }

        all_rows.extend([device_row, host_row, ratio_row])

        if device_sps > 0:
            print(f"host_memory / device ceiling ratio: {host_sps / device_sps:.3f}")

    append_summary_csv(args.summary_csv, all_rows)
    print(f"\nsummary_csv: {args.summary_csv}")

if __name__ == "__main__":
    main()