import logging
import time
from typing import Optional, Union
import numpy as np
import redis
import threading
from batchflow.simulation.simulated_cache import SimulatedCache
from heapdict import heapdict


# --------- Base Policy ---------
class BaseCachePolicy:
    def insert(self, key, score=None):
        raise NotImplementedError

    def update(self, key, score=None):
        raise NotImplementedError

    def contains(self, key) -> bool:
        raise NotImplementedError

    def remove(self, key):
        raise NotImplementedError

    def has_items(self) -> bool:
        raise NotImplementedError

    def get_score(self, key):
        raise NotImplementedError

    def get_evict_candidate(self, incoming_score=None):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


# --------- Benefit-Aware Policy ---------
class BenefitAwarePolicy(BaseCachePolicy):
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.reuse_scores = heapdict()
        self.counter = 0

    def insert(self, key, score):
        if key in self.reuse_scores:
            self.update(key, score)
        else:
            self.counter += 1
            self.reuse_scores[key] = (score, self.counter)

    def update(self, key, new_score):
        if key in self.reuse_scores:
            _, current_counter = self.reuse_scores[key]
            self.reuse_scores[key] = (new_score, current_counter)

    def contains(self, key) -> bool:
        return key in self.reuse_scores

    def remove(self, key):
        if key in self.reuse_scores:
            del self.reuse_scores[key]

    def get_score(self, key):
        return self.reuse_scores.get(key, (None, None))[0]

    def has_items(self):
        return bool(self.reuse_scores)

    def get_evict_candidate(self, incoming_score=None):
        while self.reuse_scores:
            key, (score, _) = self.reuse_scores.peekitem()
            if incoming_score is None or score <= incoming_score:
                return key
            return None
        return None

    def __len__(self):
        return len(self.reuse_scores)


# --------- LRU Policy ---------
class LRUCachePolicy(BaseCachePolicy):
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.access_times = {}  # batch_id -> last_access_time

    def insert(self, key, score=None):
        self.access_times[key] = time.time()

    def update(self, key, score=None):
        if key in self.access_times:
            self.access_times[key] = time.time()
        else:
            self.logger.warning(f"Attempted to update non-existent key: {key}")

    def contains(self, key) -> bool:
        return key in self.access_times

    def remove(self, key):
        self.access_times.pop(key, None)

    def has_items(self):
        return bool(self.access_times)

    def get_score(self, key):
        return self.access_times.get(key, None)

    def get_evict_candidate(self, incoming_score=None):
        if not self.access_times:
            return None
        return min(self.access_times.items(), key=lambda x: x[1])[0]

    def __len__(self):
        return len(self.access_times)


# --------- Cache Manager ---------
class CacheManager:
    def __init__(self, 
                 base_cache: Union[SimulatedCache, redis.Redis],
                 policy='benefit_aware',
                 logger: Optional[logging.Logger] = None):
        
        self.base_cache = base_cache
        self.policy_name = policy
        self.logger = logger or logging.getLogger(__name__)
        self.capacity = np.inf
        self.lock = threading.Lock()   # 🔑 NEW: thread safety

        if self.policy_name == 'benefit_aware':
            self.policy = BenefitAwarePolicy(logger=self.logger)
        elif self.policy_name.lower() == 'lru':
            self.policy = LRUCachePolicy(logger=self.logger)
        else:
            raise NotImplementedError(f"Policy '{policy}' not yet implemented.")

    def notify_cache_full(self):
        with self.lock:
            if self.capacity == np.inf:
                self.logger.info(f"Cache capacity discovered: {len(self.base_cache)}")
            self.capacity = len(self.base_cache)

    def is_full(self) -> bool:
        with self.lock:
            return len(self.policy) >= self.capacity

    def _evict(self, key) -> bool:
        """Internal eviction helper (already inside a lock)."""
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
                else:
                    self.logger.warning(f"Failed to evict batch {key}.")
                    return False
            else:
                self.policy.remove(key)
                return False
        except Exception as e:
            self.logger.error(f"Exception during eviction of batch {key}: {e}", exc_info=True)
            return False

    def mark_batch_access(self, batch_id: str, benefit_score: Optional[float] = None,
                          is_cached: bool = False) -> bool:
        with self.lock:
            in_policy = self.policy.contains(batch_id)

            if not is_cached and in_policy:
                self.policy.remove(batch_id)
            elif is_cached:
                self.policy.insert(batch_id, benefit_score)

            return True

    def maybe_evict_one(self, incoming_score=None):
        with self.lock:
            if self.policy_name == 'benefit_aware' and incoming_score is None:
                self.logger.error("Incoming score is required for benefit-aware eviction.")
                return False, None

            if not self.policy.has_items():
                return False, None

            evict_id = self.policy.get_evict_candidate(incoming_score)
            if evict_id is None:
                return False, None

            if self._evict(evict_id):
                return True, evict_id
            else:
                return False, None

    def get_evict_candidate(self):
        with self.lock:
            return self.policy.get_evict_candidate()

    def evict_if_cached(self, batch_id):
        with self.lock:
            if self.policy.contains(batch_id):
                self._evict(batch_id)
