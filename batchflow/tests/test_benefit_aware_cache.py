from batchflow.core.cache_manager import CacheManager
import redis
import numpy as np


CACHE_HOST = 'localhost'
CACHE_PORT = 6379

def main():
    redis_client = redis.StrictRedis(host=CACHE_HOST, port=CACHE_PORT)
    cache = CacheManager(base_cache=redis_client, policy='benefit_aware', max_capacity=3)
    cache.policy.insert('a', score=10)
    cache.policy.insert('b', score=20)
    cache.policy.insert('c', score=5)

    print("Initial cache keys:", list(cache.policy.reuse_scores.keys()))
    
    # Insert a new item that should trigger eviction
    if cache.is_full():
        evict_key = cache.policy.get_evict_candidate(incoming_score=15)
        if evict_key:
            cache._evict(evict_key)
            print(f"Evicted key: {evict_key}")
    
    cache.policy.insert('d', score=15)
    print("Cache keys after insertion:", list(cache.policy.reuse_scores.keys()))



if __name__ == "__main__":
    main()




