
import io

from batchflow.common.models import DatasetManifest
from dataclasses import dataclass
from batchflow.common.transforms import build_image_transform
from batchflow.coordinator.manifest_builder import build_s3_imagefolder_manifest
from batchflow.common.s3io import read_s3_bytes
from PIL import Image
import time

transform_name = "imagenet_train"

@dataclass(frozen=True)
class S3ImageSample:
    uri: str
    class_name: str
    label: int
    split: str

def samples_from_manifest(
    manifest: DatasetManifest,
    *,
    split: str,
) -> tuple[list[S3ImageSample], dict[str, int]]:
    samples: list[S3ImageSample] = []
    class_to_idx: dict[str, int] = {}

    for sample in manifest.samples:
        class_name = str(sample.metadata.get("class_name", ""))
        label = int(sample.metadata.get("label", 0))

        if class_name not in class_to_idx:
            class_to_idx[class_name] = label

        samples.append(
            S3ImageSample(
                uri=sample.source_uri,
                class_name=class_name,
                label=label,
                split=split,
            )
        )
    class_to_idx = dict(sorted(class_to_idx.items(), key=lambda kv: kv[1]))
    return samples, class_to_idx
    


manifest = build_s3_imagefolder_manifest(
            dataset_id="transforms_bench_cifar10",
            dataset_version="1.0",
            prefix_uri="s3://sdl-cifar10",
            split="train",
            region_name="us-west-2",
            manifest_uri="s3://sdl-cifar10/manifests/transforms_bench_cifar10_v1_train.json",
            use_cached_manifest=True,
            write_manifest_if_missing=True,
            force_rebuild=False,
        )

samples, class_to_idx = samples_from_manifest(manifest, split="train")
transform = build_image_transform(transform_name)
times = []

for sample in samples[:10]:
    print(f"Processing sample {sample.uri} with class_name={sample.class_name} and label={sample.label}")
    image_bytes = read_s3_bytes(sample.uri, region_name="us-west-2")
    
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    transform_start = time.perf_counter()
    image_tensor = transform(image)
    transform_time_sec = time.perf_counter() - transform_start
    print(f"Transform time: {transform_time_sec:.3f} seconds")
    times.append(transform_time_sec)


print(f"Average transform time over 10 samples: {sum(times)/len(times):.3f} seconds")




