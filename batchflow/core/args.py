
from dataclasses import dataclass


@dataclass
class CacheConfig:
    use_cache: bool
    cache_host: str
    cache_port: int
    cache_policy: str


@dataclass
class DatasetConfig:
    name: str
    path: str
    type: str
    batch_size: int
    num_partitions: int
    shuffle: bool
    drop_last: bool
    transform_pipeline:dict
    max_sampling_lookahead: int = 0
    trim_to_batches: int = None
    use_compression: bool = True
    consider_bottleneck_sensitivity: bool = False
    use_dynamic_partition_scheduling: bool = False
    use_prefetching: bool = False
    enable_cross_job_batch_reuse: bool = True