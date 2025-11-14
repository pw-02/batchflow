import random
from typing import List, Dict, Optional, Tuple









class BatchFlowSimulatedDataset:
    def __init__(
        self,
        samples_per_class: int,
        batch_size: int,
        num_classes: int = 1,
        num_partitions: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        pipeline: Optional[list] = None,
    ):
        self.name = "simulated_dataset"
        self.path = "."
        self.pipeline = pipeline or []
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

        # Flat list: [(sample_name, class_idx), ...]
        self._classed_items: List[Tuple[str, int]] = [
            (sample, class_idx)
            for class_idx, class_name in enumerate(self.samples)
            for sample in self.samples[class_name]
        ]

        self.num_samples = len(self._classed_items)
        self.partitions: List[List[int]] = self._create_partitions()

    def get_samples(self, indices: List[int]) -> List[Tuple[str, int]]:
        return [self._classed_items[i] for i in indices]

    def __len__(self) -> int:
        return self.num_samples

    def _create_partitions(self) -> List[List[int]]:
        indices = list(range(self.num_samples))
        if self.shuffle:
            random.shuffle(indices)
        partitions = [[] for _ in range(self.num_partitions)]
        base_size = (self.num_samples // self.num_partitions) // self.batch_size * self.batch_size
        current_partition = 0
        for idx in indices:
            if len(partitions[current_partition]) >= base_size:
                partitions[self.num_partitions - 1].append(idx)
            else:
                partitions[current_partition].append(idx)
            current_partition = (current_partition + 1) % self.num_partitions
        return partitions

    def calc_num_batches_per_epoch(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        else:
            return (self.num_samples + self.batch_size - 1) // self.batch_size


if __name__ == "__main__":
    dataset = BatchFlowSimulatedDataset(samples_per_class=10, num_classes=1, batch_size=1, num_partitions=1, shuffle=False)
    print(f"Total samples: {len(dataset)}")
    print(f"Samples in partition 0: {dataset.partitions[0]}")
    print(f"Number of batches per epoch: {dataset.calc_num_batches_per_epoch()}")
    print(f"Sample from index 0: {dataset.get_samples([0])}")