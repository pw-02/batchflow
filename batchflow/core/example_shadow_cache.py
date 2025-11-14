import time
import heapq
from collections import OrderedDict


class CacheEntry:
    """Metadata stored in shadow cache; not the tensors."""
    __slots__ = ("batch_id", "last_access", "benefit_score")

    def __init__(self, batch_id, benefit_score=0.0):
        self.batch_id = batch_id
        self.last_access = time.time()
        self.benefit_score = benefit_score


class CacheManager:
    """
    BatchFlow Shadow Cache Manager.

    Cache is split into two regions:
      - C1 (transfer buffer): batches freshly loaded by workers
      - C2 (reuse cache): batches kept for cross-job reuse

    Redis stores the actual data, CacheManager stores metadata.
    """

    def __init__(self, redis_client, capacity, transfer_ratio=0.30):
        self.redis = redis_client

        self.capacity = int(capacity)
        self.C1_cap = int(capacity * transfer_ratio)     # transfer buffer
        self.C2_cap = self.capacity - self.C1_cap        # reuse cache

        self.C1 = OrderedDict()   # transfer buffer: batch_id -> CacheEntry
        self.C2 = OrderedDict()   # reuse cache: batch_id -> CacheEntry

        self.in_flight = {}       # batch_id → ready_time (float)

        # optional metrics
        self.evictions = 0
        self.insertions = 0

    # -----------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------

    def _evict_C2_victim(self):
        """
        Selects a victim from C2 based on benefit score (lowest first).
        """
        if not self.C2:
            return None

        # lowest benefit score → best eviction candidate
        victim = min(self.C2.values(), key=lambda e: e.benefit_score)
        return victim.batch_id

    def _evict_from_C2(self):
        """
        Evict a batch from the reuse cache.
        """
        victim_id = self._evict_C2_victim()
        if victim_id is None:
            return None

        self.evictions += 1
        self.C2.pop(victim_id, None)
        try:
            self.redis.delete(victim_id)
        except Exception:
            pass
        return victim_id

    def _ensure_C1_capacity(self):
        """
        Ensures transfer buffer stays within limit.
        Eviction strategy: promote old entries to C2, then evict from C2.
        """
        while len(self.C1) > self.C1_cap:
            # Move oldest C1 entry into C2
            batch_id, entry = self.C1.popitem(last=False)
            self.insert_into_C2(entry)

    # -----------------------------------------------------------
    # Public API
    # -----------------------------------------------------------

    def mark_in_flight(self, batch_id, ready_time):
        """
        Worker has begun loading this batch.
        """
        self.in_flight[batch_id] = ready_time

    def is_in_flight(self, batch_id):
        return batch_id in self.in_flight

    def get_ready_time(self, batch_id):
        return self.in_flight.get(batch_id)

    # -----------------------------------------------------------
    # Insertions
    # -----------------------------------------------------------

    def insert_finished_batch(self, batch_id, benefit_score=0.0):
        """
        Called when a batch finishes loading by a prefetch worker.
        Batch is inserted into C1 (transfer buffer).
        """
        entry = CacheEntry(batch_id, benefit_score)
        self.insertions += 1

        # Remove from inflight tracker
        self.in_flight.pop(batch_id, None)

        # insert into C1
        self.C1[batch_id] = entry

        # store in redis
        self.redis.set(batch_id, b"TENSOR_DATA")

        # maintain C1 size constraints
        self._ensure_C1_capacity()

        return entry

    # -----------------------------------------------------------
    # Promotion to reuse cache
    # -----------------------------------------------------------

    def promote_to_C2(self, batch_id, benefit_score):
        """
        Job has consumed the batch; if it has high reuse value,
        promote from C1 → C2.
        """
        if batch_id in self.C2:
            # already in reuse cache; update score
            self.C2[batch_id].last_access = time.time()
            self.C2[batch_id].benefit_score = max(
                self.C2[batch_id].benefit_score, benefit_score
            )
            return

        entry = None

        if batch_id in self.C1:
            entry = self.C1.pop(batch_id)
        else:
            # Might be a Redis-only batch; create entry anyway
            entry = CacheEntry(batch_id)

        entry.benefit_score = benefit_score
        entry.last_access = time.time()

        self.insert_into_C2(entry)

    def insert_into_C2(self, entry: CacheEntry):
        """
        Internal: insert CacheEntry into reuse cache C2.
        If full, evict victim before inserting.
        """
        if len(self.C2) >= self.C2_cap:
            self._evict_from_C2()

        self.C2[entry.batch_id] = entry

    # -----------------------------------------------------------
    # Lookup
    # -----------------------------------------------------------

    def is_cached(self, batch_id):
        """
        Check if batch is available immediately (C1 or C2).
        """
        if batch_id in self.C1 or batch_id in self.C2:
            # update LRU semantics
            container = self.C1 if batch_id in self.C1 else self.C2
            entry = container.pop(batch_id)
            entry.last_access = time.time()
            container[batch_id] = entry
            return True

        return False

    # -----------------------------------------------------------
    # Eviction Statistics & Debug
    # -----------------------------------------------------------

    def stats(self):
        return {
            "C1": len(self.C1),
            "C2": len(self.C2),
            "in_flight": len(self.in_flight),
            "evictions": self.evictions,
            "insertions": self.insertions,
        }
