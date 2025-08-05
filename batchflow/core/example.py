import time

class BatchManager:
    def __init__(self):
        self.shadow_cache = set()      # What should be cached
        self.pending_assignments = {}  # batch_id -> {'job_id': ..., 'evict': ..., 'timestamp': ...}
        self.jobs = set()              # Registered jobs

    def request_batch(self, job_id, batch_id):
        # Decide if batch is in cache
        if batch_id in self.shadow_cache:
            return {"batch_id": batch_id, "cache_on_miss": False}
        else:
            # Not in cache, assign job to create & possibly evict
            evict_batch_id = self.choose_eviction_candidate()
            self.pending_assignments[batch_id] = {
                "job_id": job_id,
                "evict": evict_batch_id,
                "timestamp": time.time()
            }
            return {
                "batch_id": batch_id,
                "cache_on_miss": True,
                "evict_batch_id": evict_batch_id,
                "batch_creation_info": self.get_creation_info(batch_id)
            }

    def report_cached(self, job_id, batch_id):
        # Called by job after caching batch
        if batch_id in self.pending_assignments and self.pending_assignments[batch_id]["job_id"] == job_id:
            self.shadow_cache.add(batch_id)
            del self.pending_assignments[batch_id]

    def report_evicted(self, job_id, batch_id):
        # Called by job after evicting batch
        self.shadow_cache.discard(batch_id)

    def choose_eviction_candidate(self):
        # Placeholder: evict a random batch, you’d use your policy here
        return next(iter(self.shadow_cache), None)

    def get_creation_info(self, batch_id):
        # Return info needed to create this batch (e.g., dataset location, indices, transforms)
        return {"source_data": "..."}

    def audit_cache(self, redis_keys):
        # Compare real Redis cache to shadow_cache, reconcile differences
        real_cache = set(redis_keys)
        missing = self.shadow_cache - real_cache
        unexpected = real_cache - self.shadow_cache
        # Log and fix as needed

    def expire_stale_assignments(self, timeout=30):
        # Resend/cleanup tasks not confirmed within timeout seconds
        now = time.time()
        stale = [bid for bid, info in self.pending_assignments.items() if now - info['timestamp'] > timeout]
        for bid in stale:
            print(f"Assignment for batch {bid} timed out, reassigning.")
            del self.pending_assignments[bid]
