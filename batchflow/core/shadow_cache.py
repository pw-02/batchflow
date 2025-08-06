import logging
import time
from typing import Optional, Union
import redis
from batchflow.simulation.simulated_cache import SimulatedCache
from heapdict import heapdict


class BenefitAwarePolicy:
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.reuse_scores = heapdict()
        self.counter = 0

    def insert(self, key, score):
        self.counter += 1
        self.reuse_scores[key] = (score, self.counter)
    
    def remove(self, key):
        if key in self.reuse_scores:
            del self.reuse_scores[key]

    def get_evict_candidate(self, incoming_score=None):
        while self.reuse_scores:
            key, (score, _) = self.reuse_scores.peekitem()
            if score == float('inf'):
                self.reuse_scores.popitem()
                continue
            if incoming_score is None or score <= incoming_score:
                return key
            return None
        return None
    
    def update_score(self, key, new_score):
        if key in self.reuse_scores:
            _, current_counter = self.reuse_scores[key]
            self.reuse_scores[key] = (new_score, current_counter)
        else:
            self.logger.warning(f"Key {key} not found in reuse scores. Cannot update score.")

    def get_score(self, key):
        return self.reuse_scores.get(key, (None, None))[0]

    
class LRUCachePolicy:
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.access_times = {}  # batch_id -> last_access_time

    def insert(self, key, score=None):
        self.access(key)

    def update(self, key, score=None):
        self.access(key)

    def access(self, key):
        self.access_times[key] = time.time()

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

class ShadowCache:
    def __init__(self, base_cache: Union[SimulatedCache, redis.Redis], policy='benefit_aware', logger: Optional[logging.Logger] = None):
        self.base_cache = base_cache
        self.policy_name = policy
        self.logger = logger or logging.getLogger(__name__)

        if self.policy_name == 'benefit_aware':
            self.policy = BenefitAwarePolicy(logger=self.logger)
        elif self.policy_name == 'lru':
            self.policy = LRUCachePolicy(logger=self.logger)
        else:
            raise NotImplementedError(f"Policy '{policy}' not yet implemented.")

    def _evict(self, key) -> bool:
        try:
            if self.base_cache.exists(key):
                if isinstance(self.base_cache, SimulatedCache):
                    success = self.base_cache.delete(key)
                elif isinstance(self.base_cache, redis.StrictRedis):
                    success = self.base_cache.delete(key) > 0
                
                if success:
                    self.policy.remove(key)
                    self.logger.info(f"Evicted batch {key}.")
                    return True
                else:
                    self.logger.warning(f"Failed to evict batch {key}.")
                    return False
            else:
                self.policy.remove(key)
                self.logger.warning(f"Batch {key} not found in base cache; removed from reuse scores if present.")
                return False
        except Exception as e:
            self.logger.error(f"Exception during eviction of batch {key}: {e}", exc_info=True)
            return False
    
    def evict_batch(self, batch_id: str) -> bool:
        return self._evict(batch_id)
    
    def maybe_evict_one(self, incoming_score=None):
        if self.policy_name == 'benefit_aware' and incoming_score is None:
            self.logger.error("Incoming score is required for benefit-aware eviction.")
            return False, None

        if not self.policy.has_items():
            self.logger.debug("No batches in cache to evict.")
            return False, None

        evict_id = self.policy.get_evict_candidate(incoming_score)
        if evict_id is None:
            self.logger.info("No suitable batch found for eviction.")
            return False, None

        if self._evict(evict_id):
            return True, evict_id
        else:
            self.logger.error(f"Failed to evict batch {evict_id}.")
            return False, None

    
    def put_or_update_batch(self, batch_id, benefit_score=None) -> bool:
        """
        Insert or update a batch in the shadow cache.
        - For Benefit-Aware, requires a benefit score.
        - For LRU, does not require a score.
        """
        if self.policy_name == 'benefit_aware':
            if benefit_score is None:
                self.logger.error("Benefit score is required for benefit-aware caching.")
                return False
            self.policy.insert(batch_id, benefit_score)
        elif self.policy_name == 'lru':
            self.policy.insert(batch_id)
        else:
            self.logger.error(f"Unknown policy '{self.policy_name}'; cannot insert batch {batch_id}.")
            return False
        
        return True

    # def put_batch(self, batch_id, benefit_score=None) -> bool:
    #     if isinstance(self.policy, BenefitAwarePolicy):
    #         if benefit_score is None:
    #             self.logger.error("Benefit score is required for benefit-aware caching.")
    #             return False
    #         self.policy.insert(batch_id, benefit_score)
    #     elif isinstance(self.policy, LRUCachePolicy):
    #         self.policy.insert(batch_id)
    #     return True
    
 