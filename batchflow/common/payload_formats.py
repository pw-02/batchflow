from __future__ import annotations

from enum import StrEnum


class PayloadFormat(StrEnum):
    TORCH_BATCH = "torch_batch"
    JSON_RECORDS = "json_records"