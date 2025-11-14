import logging
import threading
import time
import collections
from typing import Optional, Union
import numpy as np
import redis
from heapdict import heapdict
from batchflow.core.batch import Batch
from batchflow.simulation.simulated_cache import SimulatedCache

# --------- Base Policy ---------
class BaseCachePolicy:
    def get(self, key): raise NotImplementedError
    def set(self, key): raise NotImplementedError
    def exists(self, key) -> bool: raise NotImplementedError
    def eviction_candidate(self): raise NotImplementedError
    def delete(self, key): raise NotImplementedError
    def __len__(self): raise NotImplementedError
    def list_items(self): raise NotImplementedError
    

# --------- LRU Policy ---------
class ShadowLRUPolicy(BaseCachePolicy):
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.lru  = collections.OrderedDict()
    
    def get(self, key):
        if key in self.lru:
            self.lru .move_to_end(key)
            return self.lru[key]
        return None
    
    def set(self, key):
        if key not in self.lru:
            self.lru [key] = True
        self.lru.move_to_end(key)
    
    def exists(self, key) -> bool:
        return key in self.lru
    
    def eviction_candidate(self):
        if self.lru :
            return next(iter(self.lru))
        return None

    def delete(self, key):
        if key in self.lru:
            del self.lru[key]

    def __len__(self):
        return len(self.lru)
    
    def list_items(self):
        return list(self.lru.keys())
    

# --------- MRU Policy ---------
class ShadowMRUPolicy(BaseCachePolicy):
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.mru = collections.OrderedDict()

    def get(self, key):
        if key in self.mru:
            # MRU means the last accessed becomes the most-recent
            self.mru.move_to_end(key)
            return self.mru[key]
        return None

    def set(self, key):
        if key not in self.mru:
            self.mru[key] = True
        # Always move to end to mark as "most recent"
        self.mru.move_to_end(key)

    def exists(self, key) -> bool:
        return key in self.mru

    def eviction_candidate(self):
        """Return the MOST recently used key (rightmost in OrderedDict)."""
        if self.mru:
            # Last item is MRU → eviction victim
            return next(reversed(self.mru))
        return None

    def delete(self, key):
        if key in self.mru:
            del self.mru[key]

    def __len__(self):
        return len(self.mru)

    def list_items(self):
        return list(self.mru.keys())

class ShadowFIFOPolicy(BaseCachePolicy):
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.q = collections.OrderedDict()   # preserves insertion order

    def get(self, key):
        """FIFO does NOT reorder on get."""
        return self.q.get(key, None)

    def set(self, key):
        """Insert only if new; maintain insertion order."""
        if key not in self.q:
            self.q[key] = True

    def exists(self, key) -> bool:
        return key in self.q

    def eviction_candidate(self):
        """Evict the earliest inserted key (front of OrderedDict)."""
        if self.q:
            return next(iter(self.q))
        return None

    def delete(self, key):
        if key in self.q:
            del self.q[key]

    def __len__(self):
        return len(self.q)

    def list_items(self):
        return list(self.q.keys())
    


# --------- Benefit-Aware Policy ---------
class BenefitAwarePolicy(BaseCachePolicy):
    """
    Benefit-aware eviction:
    - lower score = worse = evict first
    - score must be numeric (float)
    - counter resolves ties
    """

    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.heap = heapdict()            # key -> (score, counter)
        self.counter = 0

    # ---------------------------------------------------------
    # Insert/update
    # ---------------------------------------------------------
    def set(self, key, new_score: float = None):
        if new_score is None:
            new_score = 1.0

        if key in self.heap:
            _, ctr = self.heap[key]
            self.heap[key] = (float(new_score), ctr)
        else:
            self.counter += 1
            self.heap[key] = (float(new_score), self.counter)

    # ---------------------------------------------------------
    # Access
    # ---------------------------------------------------------
    def get(self, key):
        """Return the score (does NOT change it)."""
        if key not in self.heap:
            return None
        score, _ = self.heap[key]
        return score

    def exists(self, key):
        return key in self.heap

    # ---------------------------------------------------------
    # Eviction
    # ---------------------------------------------------------
    def eviction_candidate(self, incoming_score=None):
        """Return the lowest-benefit item."""
        if not self.heap:
            return None

        key, (score, ctr) = self.heap.peekitem()

        if incoming_score is None:
            return key   # unconditional eviction candidate

        # If incoming score is better than the worst one → evict victim
        if incoming_score > score:
            return key
        
        # Otherwise don’t evict: incoming is worse
        return None
    
    def update_score_if_exists(self, key, new_score: float):
        if key in self.heap:
            _, ctr = self.heap[key]
            self.heap[key] = (float(new_score), ctr)

    # ---------------------------------------------------------
    # Delete
    # ---------------------------------------------------------
    def delete(self, key):
        if key in self.heap:
            del self.heap[key]

    # ---------------------------------------------------------
    # Misc
    # ---------------------------------------------------------
    def __len__(self):
        return len(self.heap)

    def list_items(self):
        """Return items sorted from worst → best benefit."""
        return [k for k, (score, ctr) in sorted(self.heap.items(), key=lambda kv: kv[1])]
    

    
# --------- Benefit Aware Policy ---------
class CacheManager:
    def __init__(self,
                 base_cache: Union[SimulatedCache, redis.Redis],
                 policy='lru',
                 logger: Optional[logging.Logger] = None):
        
        self.logger = logger or logging.getLogger(__name__)
        self.base_cache = base_cache
        self.policy_name = policy #hardcodde for now
        self.lock = threading.RLock()
        
        if self.policy_name.lower() == 'lru':
            self.policy = ShadowLRUPolicy(logger=self.logger)
        elif self.policy_name.lower() == 'mru':
            self.policy = ShadowMRUPolicy(logger=self.logger)
        elif self.policy_name.lower() == 'no-evict':
            self.policy = BaseCachePolicy()  # No-op policy
        elif self.policy_name.lower() == 'fifo':
            self.policy = ShadowFIFOPolicy(logger=self.logger)
        elif self.policy_name.lower() == 'benefit_aware':
            self.policy = BenefitAwarePolicy(logger=self.logger)

    def set_batch_is_cached(self, batch:Batch, is_cached: bool = False):
        with self.lock:
            batch_id = batch.batch_id
            if not is_cached:
                self.policy.delete(batch_id)
                batch.set_not_cached()
            else:
                if isinstance(self.policy, BenefitAwarePolicy):
                    benefit_score = batch.get_benefit_score()
                    self.policy.set(batch_id, benefit_score)
                else:
                    self.policy.set(batch_id)
                batch.set_cached()
            return True
    

    def choose_eviction_candidates(self, num_needed=1, incoming_score=None) -> Optional[str]:
        with self.lock:
            if self.policy_name.lower() == 'no-evict':
                return []
            
            elif isinstance(self.policy, BenefitAwarePolicy):
                victims = []
                for _ in range(num_needed):
                    v = self.policy.eviction_candidate(incoming_score)
                    if v is None:
                        break
                    victims.append(v)
                    # IMPORTANT: do not remove from BenefitAware yet
                return victims
            else:
                victims = []
                for _ in range(num_needed):
                    v = self.policy.eviction_candidate()
                    if v is None:
                        break
                    victims.append(v)
                    # IMPORTANT: do not remove from LRU yet
                return victims
    
    
    def set_batch_evicted(self, batch:Batch):
        with self.lock:
            batch_id = batch.batch_id
            self.policy.delete(batch_id)
            batch.set_not_cached()
    
    def notify_cache_full(self):
        with self.lock:
            if self.capacity == np.inf:
                self.logger.info(f"Cache capacity discovered: {len(self.base_cache)}")
            self.capacity = len(self.base_cache)
    
    def evict_batch(self, batch:Batch) -> bool:
        with self.lock:
            batch_id = batch.batch_id
            try:
                if self.base_cache.exists(batch_id):
                    if isinstance(self.base_cache, SimulatedCache):
                        success = self.base_cache.remove(batch_id)
                    elif isinstance(self.base_cache, redis.StrictRedis):
                        success = self.base_cache.delete(batch_id) > 0
                    else:
                        success = False

                    if success:
                        self.policy.delete(batch_id)
                        self.logger.debug(f"Evicted batch {batch_id}.")
                        batch.set_not_cached()
                        return True
                self.policy.delete(batch_id)
                batch.set_not_cached()
                return False
            except Exception as e:
                self.logger.error(f"Eviction failed for {batch_id}: {e}", exc_info=True)
                return False
    
    def update_score_on_access(self, batch:Batch, benefit_score: Optional[float] = None):
        with self.lock:
            batch_id = batch.batch_id
            if isinstance(self.policy, BenefitAwarePolicy):
                if benefit_score is not None:
                    self.policy.update_score_if_exists(batch_id, benefit_score)









# # --------- Cache Manager ---------
# class CacheManager:
#     def __init__(self,
#                  base_cache: Union[SimulatedCache, redis.Redis],
#                  policy='benefit_aware',
#                  max_capacity: Optional[int] = np.inf,
#                  logger: Optional[logging.Logger] = None):
        
#         self.base_cache = base_cache
#         self.policy_name = policy
#         self.logger = logger or logging.getLogger(__name__)
#         self.capacity = max_capacity
#         self.lock = threading.RLock()
#         self.policy = ShadowLRUPolicy(logger=self.logger)

#     def is_full(self) -> bool:
#         return self.capacity != np.inf and len(self.policy) >= self.capacity

#     def _evict(self, key) -> bool:
#         try:
#             if self.base_cache.exists(key):
#                 if isinstance(self.base_cache, SimulatedCache):
#                     success = self.base_cache.delete(key)
#                 elif isinstance(self.base_cache, redis.StrictRedis):
#                     success = self.base_cache.delete(key) > 0
#                 else:
#                     success = False

#                 if success:
#                     self.policy.remove(key)
#                     self.logger.debug(f"Evicted batch {key}.")
#                     return True
#             self.policy.remove(key)
            
#             return False
#         except Exception as e:
#             self.logger.error(f"Eviction failed for {key}: {e}", exc_info=True)
#             return False
    
#     def set_batch_is_cached(self, batch_id: str, benefit_score: Optional[float] = None, is_cached: bool = False):
#         with self.lock:
            


        





#     def mark_batch_access(self, batch_id: str, benefit_score: Optional[float] = None, is_cached: bool = False):
#         with self.lock:
#             if not is_cached:
#                 self.policy.remove(batch_id)
#             else:
#                 self.policy.insert_or_update(batch_id, benefit_score or 0.0)
#             return True

#     def maybe_evict_one(self, incoming_score: Optional[float] = None):
#         with self.lock:
#             if not self.policy.has_items():
#                 return False, None

#             evict_id = self.policy.get_evict_candidate(incoming_score)
#             if evict_id is None and self.is_full():
#                 evict_id, _ = self.policy.peek_min_benefit()

#             if evict_id and self._evict(evict_id):
#                 return True, evict_id
#             return False, None

#     def get_evict_candidate(self):
#         with self.lock:
#             return self.policy.get_evict_candidate()

#     def evict_if_cached(self, batch_id):
#         with self.lock:
#             if self.policy.contains(batch_id):
#                 self._evict(batch_id)