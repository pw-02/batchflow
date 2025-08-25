import hashlib
from typing import Iterator, List, Optional, Sized, Tuple

import torch
from torch.utils.data import BatchSampler


class CoorDLBatchSampler(BatchSampler):
    """
    Deterministic, reuse-friendly batch sampler with multi-epoch support.

    - Call set_epoch(e) each epoch (like DistributedSampler) to reshuffle.
    - Yields (batch_id: str, batch_indices: List[int], is_batch_owner: bool).
    - Batch IDs include the epoch so they’re unique/stable per-epoch.
    """

    def __init__(
        self,
        data_source: Sized,
        batch_size: int,
        job_idx: int,
        num_jobs: int,
        drop_last: bool = False,
        shuffle: bool = True,
        seed: Optional[int] = None,
        epoch: int = 0,
        batch_id_salt: str = "coordl.v1",
    ):
        if not (0 <= job_idx < num_jobs):
            raise ValueError("job_idx must be in [0, num_jobs)")

        self.data_source = data_source
        self.batch_size = int(batch_size)
        self.job_idx = int(job_idx)
        self.num_jobs = int(num_jobs)
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.seed = int(seed) if seed is not None else None
        self.epoch = int(epoch)
        self.batch_id_salt = batch_id_salt.encode("utf-8")

        self._all_batches: List[List[int]] = []
        self._rebuild_for_epoch()

    # ------- public API -------
    def set_epoch(self, epoch: int) -> None:
        """Set a new epoch and rebuild internal order deterministically."""
        self.epoch = int(epoch)
        self._rebuild_for_epoch()

    def __len__(self) -> int:
        return len(self._all_batches)

    def __iter__(self) -> Iterator[Tuple[str, List[int], bool]]:
        # 1) split canonical batches into contiguous producer groups
        total = len(self._all_batches)
        per = total // self.num_jobs
        rem = total % self.num_jobs

        groups: List[List[List[int]]] = []
        cursor = 0
        for i in range(self.num_jobs):
            num = per + (1 if i < rem else 0)
            groups.append(self._all_batches[cursor : cursor + num])
            cursor += num

        # 2) interleave by "row" with per-job offset (wavefront pattern)
        max_len = max((len(g) for g in groups), default=0)
        ordered: List[List[int]] = []
        for r in range(max_len):
            for offset in range(self.num_jobs):
                prod_id = (self.job_idx + offset) % self.num_jobs
                if r < len(groups[prod_id]):
                    ordered.append(groups[prod_id][r])

        # 3) yield (batch_id, indices, is_owner)
        my_group_ids = {id(b) for b in groups[self.job_idx]}
        for batch in ordered:
            bid = self._make_batch_id(batch)
            yield bid, batch, (id(batch) in my_group_ids)

    # ------- internals -------
    def _rebuild_for_epoch(self) -> None:
        n = len(self.data_source)
        if n <= 0:
            self._all_batches = []
            return

        if self.shuffle:
            g = torch.Generator()
            # compose seed from base seed and epoch for deterministic reshuffle
            if self.seed is None:
                composed = (hash(("coordl_seed", self.epoch)) & 0xFFFFFFFF)
            else:
                composed = (self.seed ^ (hash(("epoch", self.epoch)) & 0xFFFFFFFF))
            g.manual_seed(composed)
            indices = torch.randperm(n, generator=g).tolist()
        else:
            indices = list(range(n))

        batches: List[List[int]] = []
        if self.drop_last:
            limit = (n // self.batch_size) * self.batch_size
            for i in range(0, limit, self.batch_size):
                batches.append(indices[i : i + self.batch_size])
        else:
            for i in range(0, n, self.batch_size):
                batches.append(indices[i : i + self.batch_size])

        self._all_batches = batches

    def _make_batch_id(self, batch_indices: List[int]) -> str:
        # Stable id from (salt, epoch, indices)
        h = hashlib.sha1()
        h.update(self.batch_id_salt)
        h.update(b"|ep|")
        h.update(str(self.epoch).encode("utf-8"))
        h.update(b"|idx|")
        for idx in batch_indices:
            h.update(idx.to_bytes(8, byteorder="little", signed=True))
        return h.hexdigest()


# ---------------- example main ----------------
if __name__ == "__main__":
    # Small demo: show that epochs reshuffle and IDs change with epoch.
    dataset_size = 32
    batch_size = 4
    num_jobs = 3
    seed = 123
    drop_last = False
    shuffle = True

    for epoch in (0, 1):
        print(f"\n=== EPOCH {epoch} ===")
        for job_idx in range(num_jobs):
            sampler = CoorDLBatchSampler(
                data_source=range(dataset_size),
                batch_size=batch_size,
                job_idx=job_idx,
                num_jobs=num_jobs,
                shuffle=shuffle,
                drop_last=drop_last,
                seed=seed,
                epoch=epoch,
            )
            # (If using a persistent sampler instance in training, call sampler.set_epoch(epoch) instead)
            row = []
            for k, (bid, idxs, owner) in enumerate(sampler):
                # just show first 6 batches to keep output tidy
                if k < 6:
                    row.append(f"{k:02d}:{bid[:6]}{'*' if owner else ' '}")
            print(f"job {job_idx}: " + "  ".join(row))
        print("(* marks owner)")
