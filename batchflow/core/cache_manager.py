import logging
import threading
from typing import Optional, Union
import numpy as np
import redis
from heapdict import heapdict
from batchflow.simulation.simulated_cache import SimulatedCache

# --------- Benefit-Aware Policy ---------
class BenefitAwarePolicy:
    """
    Benefit-aware eviction policy:
    - Higher benefit_score => more valuable to keep
    - Evicts the lowest-benefit item (min-heap on priority)
    - Ties broken by insertion order (older evicted first)
    """
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.reuse_scores = heapdict()  # key -> (priority, counter)
        self.counter = 0

    def cache_length(self) -> int:
        return len(self.reuse_scores)

    def insert_or_update(self, key, benefit_score: float):
        if benefit_score is None:
            benefit_score = 0.0
        priority = -float(benefit_score)
        self.counter += 1
        self.reuse_scores[key] = (priority, self.counter)
        self.logger.debug(f"Inserted/updated {key}: benefit={benefit_score}, priority={priority}, order={self.counter}")

    def peek_min_benefit(self):
        """Return (key, benefit) of lowest-benefit item without removing it."""
        if not self.reuse_scores:
            return None
        key, (priority, _) = self.reuse_scores.peekitem()
        return key, -priority

    def get_evict_candidate(self, incoming_score: Optional[float] = None):
        """Return candidate key if it makes sense to evict."""
        if not self.reuse_scores:
            return None

        key, (priority, _) = self.reuse_scores.peekitem()
        current_lowest_benefit = -priority

        if incoming_score is None or current_lowest_benefit < incoming_score:
            return key
        return None

    def contains(self, key) -> bool:
        return key in self.reuse_scores

    def remove(self, key):
        if key in self.reuse_scores:
            del self.reuse_scores[key]
            self.logger.debug(f"Removed {key} from policy.")

    def get_score(self, key):
        val = self.reuse_scores.get(key)
        return -val[0] if val else None

    def has_items(self) -> bool:
        return bool(self.reuse_scores)

    def __len__(self):
        return len(self.reuse_scores)


# --------- Cache Manager ---------
class CacheManager:
    def __init__(self,
                 base_cache: Union[SimulatedCache, redis.Redis],
                 policy='benefit_aware',
                 max_capacity: Optional[int] = np.inf,
                 logger: Optional[logging.Logger] = None):
        
        self.base_cache = base_cache
        self.policy_name = policy
        self.logger = logger or logging.getLogger(__name__)
        self.capacity = max_capacity
        self.lock = threading.RLock()
        self.policy = BenefitAwarePolicy(logger=self.logger)

    def is_full(self) -> bool:
        return self.capacity != np.inf and len(self.policy) >= self.capacity

    def _evict(self, key) -> bool:
        try:
            if self.base_cache.exists(key):
                if isinstance(self.base_cache, SimulatedCache):
                    success = self.base_cache.delete(key)
                elif isinstance(self.base_cache, redis.StrictRedis):
                    success = self.base_cache.delete(key) > 0
                else:
                    success = False

                if success:
                    self.policy.remove(key)
                    self.logger.debug(f"Evicted batch {key}.")
                    return True
            self.policy.remove(key)
            
            return False
        except Exception as e:
            self.logger.error(f"Eviction failed for {key}: {e}", exc_info=True)
            return False

    def mark_batch_access(self, batch_id: str, benefit_score: Optional[float] = None, is_cached: bool = False):
        with self.lock:
            if not is_cached:
                self.policy.remove(batch_id)
            else:
                self.policy.insert_or_update(batch_id, benefit_score or 0.0)
            return True

    def maybe_evict_one(self, incoming_score: Optional[float] = None):
        with self.lock:
            if not self.policy.has_items():
                return False, None

            evict_id = self.policy.get_evict_candidate(incoming_score)
            if evict_id is None and self.is_full():
                evict_id, _ = self.policy.peek_min_benefit()

            if evict_id and self._evict(evict_id):
                return True, evict_id
            return False, None

    def get_evict_candidate(self):
        with self.lock:
            return self.policy.get_evict_candidate()

    def evict_if_cached(self, batch_id):
        with self.lock:
            if self.policy.contains(batch_id):
                self._evict(batch_id)
