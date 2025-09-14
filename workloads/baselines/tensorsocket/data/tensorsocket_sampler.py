from torch.utils.data.sampler import BatchSampler, SequentialSampler, RandomSampler
from typing import Iterator, List, Optional, Sized, Tuple
import torch


class TensorSocketBatchSampler(BatchSampler):
    def __init__(
        self,
        data_source: Sized,
        batch_size: int,
        epoch: int = 0,
        drop_last: bool = False,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        self.epoch = int(epoch)

        # Create generator with seed
        self.generator = torch.Generator().manual_seed(seed) if seed is not None else None

        # Choose the appropriate sampler based on shuffle argument
        if shuffle:
            sampler = RandomSampler(data_source, generator=self.generator)
        else:
            sampler = SequentialSampler(data_source)

        # Initialize the base BatchSampler with the chosen sampler
        super().__init__(sampler, batch_size, drop_last)

    def __iter__(self) -> Iterator[Tuple[str, List[int]]]:
        # enumerate to get batch index within the epoch
        for idx, batch_indices in enumerate(super().__iter__()):
            batch_id = f"e{self.epoch}_b{idx}"
            yield (batch_id, batch_indices)

    def set_epoch(self, epoch: int) -> None:
        """Set a new epoch."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return super().__len__()
# -------------------------------
# Example Dataset
# -------------------------------
class ToyDataset(torch.utils.data.Dataset):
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
    from torch.utils.data import DataLoader
    dataset = ToyDataset(size=25)

    sampler = TensorSocketBatchSampler(dataset, batch_size=5, shuffle=True, seed=42, epoch=0)
    dataloader = DataLoader(dataset, batch_sampler=sampler)

    # Simulate multiple epochs
    for epoch in range(3):
        print(f"\n--- Epoch {epoch} ---")
        sampler.set_epoch(epoch)  # update sampler epoch before looping

        for batch_id, batch_indices in dataloader.batch_sampler:
            batch_data = [dataset[i] for i in batch_indices]
            print(f"Batch ID: {batch_id}, Batch Data: {batch_data}")