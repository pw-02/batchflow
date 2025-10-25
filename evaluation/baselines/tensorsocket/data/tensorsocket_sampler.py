import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import BatchSampler, SequentialSampler, RandomSampler
from typing import Iterator, List, Optional, Sized, Tuple


class TensorSocketBatchSampler(BatchSampler):
    def __init__(
        self,
        data_source: Sized,
        batch_size: int,
        drop_last: bool = False,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        self.data_source = data_source
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.base_seed = seed
        self.epoch = -1  # will be incremented on first __iter__()

        # initialize with a default sampler (will be rebuilt each epoch)
        sampler = SequentialSampler(data_source)
        super().__init__(sampler, batch_size, drop_last)

    def __iter__(self) -> Iterator[Tuple[str, List[int]]]:
        # increment epoch automatically
        self.epoch += 1

        # create new generator per epoch if seed is given
        generator = None
        if self.base_seed is not None:
            generator = torch.Generator().manual_seed(self.base_seed + self.epoch)

        # choose sampler type
        if self.shuffle:
            sampler = RandomSampler(self.data_source, generator=generator)
        else:
            sampler = SequentialSampler(self.data_source)

        # rebuild BatchSampler for this epoch
        inner = BatchSampler(sampler, self.batch_size, self.drop_last)

        for idx, batch_indices in enumerate(inner):
            batch_id = f"e{self.epoch}_b{idx}"
            yield (batch_id, batch_indices)

    def __len__(self) -> int:
        return super().__len__()


# -------------------------------
# Example Dataset
# -------------------------------
class ToyDataset(Dataset):
    def __init__(self, size=20):
        self.data = list(range(size))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# -------------------------------
# Example Usage
# -------------------------------
if __name__ == "__main__":
    dataset = ToyDataset(size=25)

    sampler = TensorSocketBatchSampler(
        dataset,
        batch_size=5,
        shuffle=True,
        seed=42,  # ensures reproducible shuffles across runs
    )
    dataloader = DataLoader(dataset, batch_sampler=sampler)

    for epoch in range(3):  # simulate training epochs
        print(f"\n--- Epoch {epoch} ---")
        for batch_id, batch_indices in dataloader.batch_sampler:
            batch_data = [dataset[i] for i in batch_indices]
            print(f"Batch ID: {batch_id}, Batch Data: {batch_data}")
