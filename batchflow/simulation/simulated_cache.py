import collections
import random
import time
from typing import Any, Optional, Tuple

import numpy as np



class SimulatedCache:
    def __init__(self, capacity: int, 
                 policy: str = "no-evict", 
                 num_jobs: int = 1, 
                 evict_after_use: bool = False,
                 logger: Optional[Any] = None):
        
        self.capacity = capacity
        self.cache = set()
        self.policy = policy  # "no-evict" (default), could extend to "lru", "benefit_aware"
        self.max_size_used = 0
        self.num_jobs = num_jobs
        self.batch_requests_counter: dict[str, int] = {}
        self.evict_after_use = evict_after_use
        self.logger = logger
    
    def get(self, batch_id: str) -> bool:
        hit = batch_id in self.cache
        self.batch_requests_counter[batch_id] = self.batch_requests_counter.get(batch_id, 0) + 1
        #remove from cache if all jobs have requested it (simulating one-time use)
        if self.evict_after_use and self.batch_requests_counter[batch_id] >= self.num_jobs:
            self.cache.discard(batch_id)
        return hit
    
    def set(self, batch_id: str) -> bool:
        """
        Attempt to insert a batch into cache.
        Returns True if added, False if not (e.g., cache full under no-evict policy).
        """
        if self.evict_after_use and self.batch_requests_counter[batch_id] >= self.num_jobs:
            return False  # Do not cache if all jobs have already requested it

        if len(self.cache) < self.capacity:
            self.cache.add(batch_id)
            self.max_size_used = max(self.max_size_used, len(self.cache))
            return True
        else:
            if self.policy == "no-evict":
                self.max_size_used = max(self.max_size_used, len(self.cache))
                # LOGGER.debug(f"Cache full (policy=no-evict). Skipped insert for {batch_id}")
                return False
            else:
                # Placeholder for future eviction policies
                self.max_size_used = max(self.max_size_used, len(self.cache))   
                if self.logger:
                    self.logger.warning(f"Policy '{self.policy}' not implemented. Insert skipped for {batch_id}")
                return False
            
    def remove(self, batch_id: str):
        if batch_id in self.cache:
            self.cache.discard(batch_id)
            #check if it was removed
            if batch_id not in self.cache:
                return True
            else:
                return False


            # LOGGER.debug(f"Cache remove: {batch_id} (size={len(self.cache)}/{self.capacity})")
    
    def is_full(self) -> bool:
        return len(self.cache) >= self.capacity
    
    def list_items(self):
        return list(self.cache)
    
    def __len__(self):
        return len(self.cache)
    
    def __repr__(self):
        return f"SimulatedCache(size={len(self.cache)}, capacity={self.capacity}, policy='{self.policy}')"
    
    def exists(self, batch_id: str) -> bool:
        return batch_id in self.cache












# class SimulatedCache:
    
#     def __init__(self, capacity: int = np.inf, eviction_policy: str = "noevict"): #"lru", "fifo", "mru", "random", "noevict"
#         self.cache = collections.OrderedDict()  # batch_id -> set of seen jobs
#         self._timestamps = {}
#         self.capacity = capacity
#         self.policy = eviction_policy
#         self.max_size_used = 0
    
#     # def batch_exists(self, batch_id) -> bool:
#     #     return batch_id in self.cache
    
#     def exists(self, batch_id) -> bool:
#         """Check if a batch exists in the cache."""
#         return batch_id in self.cache

#     def get_batch(self, batch_id) -> bool:
#         if self.exists(batch_id):
#             if self.policy in ("lru", "mru"):
#                 self.cache.move_to_end(batch_id)
#             return True
#         else:
#             return False
            
#     def put_batch(self, batch_id) -> Tuple[bool, Optional[str]]:
        
#         if batch_id in self.cache:
#             return True, None  # Already cached, no eviction

#         if self.cache_is_full():
#             if self.policy == "noevict":
#                 return False, None  # Cannot insert and cannot evict
#             evicted_batch_id = self._evict_one()
#         else:
#             evicted_batch_id = None

#         self.cache[batch_id] = True
#         self._timestamps[batch_id] = time.time()
#         self.max_size_used = max(self.max_size_used, len(self.cache))
#         return True, evicted_batch_id
    
#     def cache_is_full(self) -> bool:
#         """Determine if adding one more batch would exceed capacity."""
#         return (len(self.cache) + 1) > self.capacity

        
#     def remove_batch(self, batch_id: Any) -> bool:
#         """Remove a specific batch from the cache if it exists.

#         Returns:
#             True if the batch was removed, False if it was not in the cache.
#         """
#         if batch_id in self.cache:
#             self.cache.pop(batch_id, None)
#             self._timestamps.pop(batch_id, None)
#             return True
#         return False
    
#     def delete(self, batch_id: Any) -> bool:
#         """Alias for remove_batch to maintain compatibility with Redis-like interfaces."""
#         return self.remove_batch(batch_id)
    

#     def _evict_one(self):
#         if self.policy == "lru":
#             batch_id = self.cache.popitem(last=False)
#             # return batch_id        
#         if self.policy == "fifo":
#             batch_id = min(self._timestamps, key=self._timestamps.get)
#             self.cache.pop(batch_id, None)
        
#         if self.policy == "mru":
#             batch_id, _ = self.cache.popitem(last=True)

#         if self.policy == "random":
#             batch_id = random.choice(list(self.cache.keys()))
#             self.cache.pop(batch_id, None)
#         self._timestamps.pop(batch_id, None)
#         return batch_id
     
#     def current_usage_gb(self, size_per_batch_gb: float) -> float:
#         return len(self.cache) * size_per_batch_gb
    
#     def __len__(self):
#         """Return the number of batches currently in the cache."""
#         return len(self.cache)