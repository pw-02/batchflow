import functools
from typing import List, Dict, Optional

class DummyImageFolderDataset:
    def __init__(
        self,
        samples_per_class,
        num_classes,
        batch_size,
        num_partitions,
        shuffle = False,
        drop_last = False,
        pipeline=None,
    ):
        self.name = "simulated_dataset"
        self.path = "."
        self.pipeline = pipeline
        self.batch_size = batch_size
        self.num_partitions = num_partitions
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.num_classes = num_classes
        self.samples_per_class = samples_per_class

        # Build dummy sample dict {class_name: [sample_id, ...]}
        self.samples: Dict[str, List[str]] = {
            f"class_{i}": [f"class_{i}_sample_{j}" for j in range(self.samples_per_class)]
            for i in range(self.num_classes)
        }

        self.partitions = self._create_partitions()

    @functools.cached_property
    def _classed_items(self):
        # Flat list: [(sample_name, class_idx), ...]
        return [
            (sample, class_idx)
            for class_idx, class_name in enumerate(self.samples)
            for sample in self.samples[class_name]
        ]

    def get_samples(self, indices: List[int]):
        return [self._classed_items[i] for i in indices]

    def __len__(self):
        return len(self._classed_items)

    def _create_partitions(self):
        partitions = [[] for _ in range(self.num_partitions)]
        current_partition = 0
        total_items = len(self._classed_items)
        base_partition_size = (total_items // self.num_partitions) // self.batch_size * self.batch_size

        for idx, _ in enumerate(self._classed_items):
            if len(partitions[current_partition]) >= base_partition_size:
                partitions[self.num_partitions - 1].append(idx)
            else:
                partitions[current_partition].append(idx)
            current_partition = (current_partition + 1) % self.num_partitions

        return partitions
