from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from typing import Any, Iterator, Optional
from urllib.parse import urlparse

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


@dataclass(frozen=True)
class S3Location:
    bucket: str
    key: str


def parse_s3_uri(uri: str) -> S3Location:
    parsed = urlparse(uri)
    if parsed.scheme != "s3":
        raise ValueError(f"expected s3:// URI, got: {uri}")

    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    if not bucket or not key:
        raise ValueError(f"invalid S3 URI: {uri}")

    return S3Location(bucket=bucket, key=key)


@lru_cache(maxsize=8)
def get_s3_client(
    region_name: Optional[str] = None,
    max_pool_connections: int = 100
):
    """
    Reuse boto3 clients. Credentials resolve through the standard AWS provider chain.
    """
    config = Config(max_pool_connections=max_pool_connections)

    if region_name:
        return boto3.client("s3", region_name=region_name, config=config)
    return boto3.client("s3", config=config)


def read_s3_bytes(uri: str, *, region_name: Optional[str] = None, s3_client: Optional[boto3.client] = None) -> bytes:
    loc = parse_s3_uri(uri)
    s3 = s3_client or get_s3_client(region_name)
    resp = s3.get_object(Bucket=loc.bucket, Key=loc.key)
    return resp["Body"].read()


def iter_s3_prefix(
    prefix_uri: str,
    *,
    region_name: Optional[str] = None,
) -> Iterator[str]:
    """
    Yield full s3:// URIs under a prefix.
    """
    loc = parse_s3_uri(prefix_uri)
    s3 = get_s3_client(region_name)
    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=loc.bucket, Prefix=loc.key):
        for item in page.get("Contents", []):
            key = item["Key"]
            if key.endswith("/"):
                continue
            yield f"s3://{loc.bucket}/{key}"


def s3_key_exists(uri: str, region_name: str | None = None) -> bool:
    loc = parse_s3_uri(uri)
    s3 = get_s3_client(region_name=region_name)
    try:
        s3.head_object(Bucket=loc.bucket, Key=loc.key)
        return True
    except ClientError:
        return False


def read_s3_json(uri: str, region_name: str | None = None) -> dict[str, Any] | list[Any]:
    loc = parse_s3_uri(uri)
    s3 = get_s3_client(region_name=region_name)
    resp = s3.get_object(Bucket=loc.bucket, Key=loc.key)
    return json.loads(resp["Body"].read().decode("utf-8"))


def write_s3_json(
    uri: str,
    payload: Any,
    region_name: str | None = None,
) -> None:
    loc = parse_s3_uri(uri)
    s3 = get_s3_client(region_name=region_name)
    s3.put_object(
        Bucket=loc.bucket,
        Key=loc.key,
        Body=json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        ContentType="application/json",
    )