# batchflow/client/data_loaders.py
from PIL import Image
from io import BytesIO
import torch
import torchvision.transforms as T
import boto3
import os


class BaseLoader:
    """Abstract base loader for decoding sample data."""
    def load(self, sample):
        raise NotImplementedError


class LocalImageLoader(BaseLoader):
    """Loads images from local disk."""
    def load(self, sample):
        path = sample.path or sample.uri  # support both field names
        img = Image.open(path).convert("RGB")
        transform = T.Compose([T.Resize((32, 32)), T.ToTensor()])
        return transform(img), sample.label


class S3ImageLoader(BaseLoader):
    """Loads images directly from S3."""
    def __init__(self):
        self.s3 = boto3.client("s3")

    def _parse_s3(self, path):
        assert path.startswith("s3://")
        path = path[5:]
        bucket, key = path.split("/", 1)
        return bucket, key

    def load(self, sample):
        path = sample.path or sample.uri
        bucket, key = self._parse_s3(path)
        obj = self.s3.get_object(Bucket=bucket, Key=key)
        img = Image.open(BytesIO(obj["Body"].read())).convert("RGB")
        transform = T.Compose([T.Resize((32, 32)), T.ToTensor()])
        return transform(img), sample.label


class DummyLoader(BaseLoader):
    """Fallback for unknown source types."""
    def load(self, sample):
        x = torch.zeros((3, 32, 32))
        y = torch.tensor(sample.label)
        return x, y


# Registry pattern for extensibility
LOADER_REGISTRY = {
    "local": LocalImageLoader(),
    "s3": S3ImageLoader(),
}


def get_loader(source_type: str):
    """Return loader instance by source type."""
    return LOADER_REGISTRY.get(source_type.lower(), DummyLoader())
