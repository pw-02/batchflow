
from dataclasses import dataclass

@dataclass
class DatasetConfig:
    name: str
    path: str
    type: str
    batch_size: int
    num_partitions: int
    shuffle: bool
    drop_last: bool
    pipeline:dict
    max_sampling_lookahead: int = 0
    trim_to_batches: int = None
    use_compression: bool = True
    consider_bottleneck_sensitivity: bool = False
    use_dynamic_partition_scheduling: bool = False