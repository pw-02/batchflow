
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