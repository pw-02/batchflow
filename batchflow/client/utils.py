from dataclasses import dataclass

@dataclass
class DataloadMetrics:
    batch_id: str
    cache_polling_time: float
    fetch_time: float
    transform_time: float
    cache_hit: bool
    batch_is_cached: bool
    grpc_overhead: float
    total_time: float
