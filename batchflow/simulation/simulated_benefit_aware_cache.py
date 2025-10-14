import heapq
import logging
from collections import deque
import random
from typing import Dict, List, Set, Tuple, Optional, Any
import math


# ---------------- Event ----------------
class Event:
    __slots__ = ("time", "etype", "job_id", "batch")

    def __init__(self, time: float, etype: str,
                 job_id: Optional[str] = None,
                 batch: Optional[str] = None):
        self.time = float(time)
        self.etype = etype                # "loader", "processor", "prefetch_done"
        self.job_id = job_id
        self.batch = batch

    def __lt__(self, other: "Event"):
        return self.time < other.time

    def __repr__(self):
        return f"Event(t={self.time:.3f}, type={self.etype}, job={self.job_id}, batch={self.batch})"

# ---------------- Batch ----------------
class Batch:
    def __init__(self, batch_id: str):
        self.id = batch_id
        self.access_count = 0   # how many times jobs have accessed this batch
        self.in_progress = False

    def record_access(self):
        self.access_count += 1

    def __repr__(self):
        return f"Batch({self.id}, access_count={self.access_count})"

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if isinstance(other, Batch):
            return self.id == other.id
        return False


# ---------------- Job ----------------
class Job:
    def __init__(self, job_id: str, start_time: float,
                 processing_speed: float, batches: List[str], max_buffer_size: int):
        self.id = job_id
        self.start_time = start_time
        self.processing_speed = processing_speed  # seconds per batch
        # self.batches = batches
        self.all_batches = list(batches)
        self.pending_batches = deque(batches)
        self.batch_positions = {b: i for i, b in enumerate(batches)}


        self.next_batch_index = 0
        self.buffer = deque()
        self.stall_time = 0.0
        self.completion_time: Optional[float] = None
        self.next_ready_time: float = start_time
        self.max_queue = max_buffer_size  # max number of prefetched batches in buffer
        self.cache_hits = 0
        self.cache_misses = 0
        self.logger = logging.getLogger(f"Job-{self.id}")

    def has_more_batches(self) -> bool:
        #check if any pending batches are not in progress
        if not self.pending_batches:
            return False
        return any(not b.in_progress for b in self.pending_batches)

    def peek_next_batch(self) -> str:
        return self.pending_batches[0] if self.pending_batches else None
    
    def pop_next_batch(self) -> Optional["Batch"]:
        """Remove and return the next batch (once it's finished loading)."""
        if self.pending_batches:
            batch = self.pending_batches.popleft()
            self.batch_positions.pop(batch, None)
            return batch

        return None
    
    def find_next_batch_to_load(self) -> Optional["Batch"]:
        """Return the next batch that is not already marked in progress."""
        for b in self.pending_batches:
            if not b.in_progress:
                b.in_progress = True
                return b
        return None
    
    def pop_batch_by_id(self, batch_id: str) -> Optional["Batch"]:
        """Remove and return the batch with the specified ID."""
        for idx, batch in enumerate(self.pending_batches):
            if batch.id == batch_id:
                # deque has no pop(index), so rebuild
                del self.pending_batches[idx]
                self.batch_positions.pop(batch, None)   # remove from positions
                return batch
        return None

    def add_batch_to_buffer(self, batch: str, ready_time: float):
        self.buffer.append((batch, ready_time))
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(f"[{self.id}] Added batch {batch} to buffer (ready@{ready_time:.3f}), buffer_size={len(self.buffer)}")

    def consume_batch(self, current_time: float) -> Tuple[Optional[str], Optional[float]]:
        if not self.buffer:
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(f"[{self.id}] Tried to consume but buffer empty")
            return None, None
        batch, _ = self.buffer.popleft()
        finish_time = current_time + self.processing_speed
        self.next_ready_time = finish_time
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(f"[{self.id}] Consumed {batch}, will finish@{finish_time:.3f}, buffer_size={len(self.buffer)}")
        return batch, finish_time


# ---------------- Cache ----------------
class Cache:
    """Cache with pluggable eviction policies and job-based eviction (batch evicted once all jobs accessed it)."""

    def __init__(self,
                 capacity: Optional[int],
                 hit_time: float,
                 miss_time: float,
                 jobs: Dict[str, Job],
                 policy: str = "no-evict",
                 log: bool = False):
        self.capacity = capacity
        self.hit_time = hit_time
        self.miss_time = miss_time
        self.policy = policy
        self.max_capacity_used = 0
        self.num_jobs = len(jobs)
        self.job_map = jobs


        # State
        self.store: Set[str] = set()
        self.inflight: Dict[str, float] = {}
        self.last_access: Dict[str, float] = {}
        self.insert_time: Dict[str, float] = {}
        self.freq: Dict[str, int] = {}  # access frequency (for LFU)
        # Precompute batch positions for deadline-aware eviction
       

        self.logger = logging.getLogger("Cache")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.DEBUG if log else logging.CRITICAL)

    def is_cached(self, batch: Batch) -> bool:
        return batch in self.store

    def is_inflight(self, batch: Batch) -> bool:
        return batch in self.inflight

    def mark_inflight(self, batch: Batch, ready_time: float):
        self.inflight[batch] = ready_time
        self.logger.debug(f"[CACHE] Inflight {batch} -> ready@{ready_time:.3f}")

    def complete_prefetch(self, batch: Batch, now: float):
        self.inflight.pop(batch, None)
        
        if self.capacity is not None and len(self.store) >= self.capacity:
            if self.policy == "no-evict":
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(f"[CACHE] Prefetch skipped {batch} (cache full, policy=no-evict)")
                return  # do not add
            
            if self.policy in ["lru", "fifo", "random", "lfu"]:
                # Classic policies: always admit new item
                self.evict(now)
                self._add(batch, now)
            else:
                # Benefit-aware policies: compare scores
                worst = self._find_worst(now)
                incoming_score = self._score(batch, now)
                worst_score = self._score(worst, now)

                # print(f"[CACHE] Incoming {batch} (score={incoming_score:.3f}) vs Worst {worst} (score={worst_score:.3f})")
                if incoming_score > worst_score:
                        # print(f"[CACHE] Replace {worst} (score={worst_score:.3f}) with {batch} (score={incoming_score:.3f})")
                        self._remove(worst, reason=f"replaced by {batch}")
                        self._add(batch, now)
                else:
                    self.logger.debug(f"[CACHE] Reject {batch} (score={incoming_score:.3f} <= worst={worst_score:.3f})")
                    return
        else:
            self._add(batch, now)
    
    def _add(self, batch: str, now: float):
        self.store.add(batch)
        self.last_access[batch] = now
        self.insert_time[batch] = now
        self.freq[batch] = 0
        self.max_capacity_used = max(self.max_capacity_used, len(self.store))
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(f"[CACHE] Commit {batch} at t={now:.3f})")

    def _remove(self, batch: str, reason: str):
        if batch in self.store:
            self.store.remove(batch)
        self.last_access.pop(batch, None)
        self.insert_time.pop(batch, None)
        self.freq.pop(batch, None)
        self.logger.debug(f"[CACHE] Evict {batch} ({reason})")
    
        # ---------------- Eviction ----------------
    def evict(self, now: float):
        if not self.store:
            return
        worst = self._find_worst(now)
        self._remove(worst, reason=f"policy={self.policy}")


    def access(self, batch: Batch, now: float) -> float:

        if batch in self.store:
            self.last_access[batch] = now
            self.freq[batch] += 1
            # self.logger.debug(f"[CACHE] Access {batch} at t={now:.3f}")
            return self.hit_time
        
        elif batch in self.inflight:
            wait = max(0.0, self.inflight[batch] - now)
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(f"[CACHE] Access inflight {batch} at t={now:.3f}, wait={wait:.3f}")
            return  wait
        else:
            ready_time = now + self.miss_time
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(f"[CACHE] Miss {batch}, will be ready@{ready_time:.3f}")
            return self.miss_time
    
    def _find_worst(self, now: float) -> str:
            """Find victim according to policy."""
            if self.policy == "lru":
                return min(self.store, key=lambda b: self.last_access.get(b, float("-inf")))
            elif self.policy == "fifo":
                return min(self.store, key=lambda b: self.insert_time.get(b, float("inf")))
            elif self.policy == "lfu":
                return min(self.store, key=lambda b: self.freq.get(b, 0))
            elif self.policy == "random":
                return random.choice(list(self.store))
            elif self.policy == "stall-aware":
                return min(self.store, key=lambda b: self._stall_benefit(b, now))
            elif self.policy == "deadline-aware":
                return min(self.store, key=lambda b: self._deadline_score(b, now))
            else:
                return min(self.store)  # fallback
    
    def _score(self, batch: str, now: float) -> float:
        """Scoring function for admission control."""
        if self.policy == "stall-aware":
            return self._stall_benefit(batch, now)
        elif self.policy == "deadline-aware":
            return -self._deadline_score(batch, now)  # smaller deadline = higher priority
        else:
            return 1.0  # default
    
    def _stall_benefit(
        self, b: str, now: float, alpha: float = 1.0, beta: float = 1.0, gamma: float = 0.0
    ) -> float:
        """
        Compute the benefit of keeping batch `b` in the cache.
        - Higher = more valuable
        - alpha: fast jobs get higher weight
        - beta: batches needed sooner get higher weight (urgency)
        - gamma: batches shared across jobs get bonus
        """
        # How many jobs still need this batch
        jobs_needing_b = [j for j in self.job_map.values() if b in j.pending_batches]
        rem = len(jobs_needing_b)
        if rem == 0:
            return 0.0

        max_inv_speed = max(1.0 / j.processing_speed for j in self.job_map.values())
        benefit = 0.0

        for j in jobs_needing_b:
            # Stall sensitivity: fast jobs get more weight
            stall_norm = (1.0 / j.processing_speed) / max_inv_speed
            dist = j.batch_positions.get(b)
            if dist is None:
                continue
            eta = dist * j.processing_speed

            # ETA to when this job needs the batch
            eta = dist * j.processing_speed

            # Urgency: exponential decay (tighter than 1/(1+eta))
            urgency_score = math.exp(-eta)
            benefit += alpha * stall_norm + beta * urgency_score

        # Shared benefit reward
        benefit += gamma * rem
        return benefit


    def _deadline_score(self, b: str, now: float) -> float:
        deadlines = []
        for j in self.job_map.values():
            if b in j.pending_batches:
                idx = list(j.pending_batches).index(b)
                deadlines.append(j.start_time + idx * j.processing_speed)

        return min(deadlines) if deadlines else float("inf")



# ---------------- PrefetchSim ----------------
class PrefetchSim:
    def __init__(self,
                 jobs: Dict[str, Job],
                 cache: Cache,
                 log: bool = False,
                 num_torch_workers: int = 2):

        self.jobs = jobs
        self.cache = cache
        self.event_q: List[Event] = []
        self.time_now = 0.0
        self.prefetch_ptrs: Dict[str, int] = {jid: 0 for jid in jobs}
        self.timeline: List[Tuple[float, str, str, str]] = []

        self.logger = logging.getLogger("PrefetchSim")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.DEBUG if log else logging.CRITICAL)


        # seed prefetch slots
        for jid, j in jobs.items():
            demand = 1.0 / j.processing_speed
            n_concurrent = math.ceil(demand * cache.miss_time)
            for _ in range(n_concurrent):
                self._launch_prefetch(jid, start_time=0.0)
        
        # seed job events
        for j in jobs.values():
            for _ in range(num_torch_workers):
                if j.has_more_batches():
                    batch = j.find_next_batch_to_load()
                    heapq.heappush(self.event_q, Event(j.start_time, "loader", job_id=j.id, batch=batch))
            heapq.heappush(self.event_q, Event(j.start_time, "processor", job_id=j.id))


    def _launch_prefetch(self, jid: str, start_time: float, lookahead: int = 1000):
        j = self.jobs[jid]
        demand = 1.0 / j.processing_speed
        n_concurrent = math.ceil(demand * self.cache.miss_time) + 2 #buffer

        #ensure the next n_concurrent batches are prefetched
        lookahead = list(j.pending_batches)[:n_concurrent] 

        # Bound the slice to next_batch_index + lookahead
        for b in lookahead:
            if not (self.cache.is_cached(b) or self.cache.is_inflight(b)):
                finish_t = start_time + self.cache.miss_time
                self.cache.mark_inflight(b, finish_t)
                heapq.heappush(
                    self.event_q,
                    Event(finish_t, "prefetch_done", job_id=jid, batch=b),
                )
                self.logger.debug(f"[{jid}] Prefetch launched {b}, finish@{finish_t:.3f}")
                return  # stop after launching one batch

        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(f"[{jid}] No batch to prefetch in next {lookahead}")
        heapq.heappush(self.event_q, Event(start_time + 0.1, "prefetch_retry", job_id=jid))

    def run(self):
        self.logger.debug("=== Simulation Start ===")
        while self.event_q:
            event = heapq.heappop(self.event_q)
            self.time_now = event.time
            self.logger.debug(f"[t={self.time_now:.3f}] POP {event}")
   
            if event.etype == "loader":
                j = self.jobs[event.job_id]
                
                if not j.has_more_batches() and not event.batch:
                    continue

                if len(j.buffer) >= j.max_queue:
                    if self.logger.isEnabledFor(logging.DEBUG):
                        self.logger.debug(f"[{j.id}] Loader stalled, buffer full")
                    heapq.heappush(self.event_q, Event(self.time_now + 0.1, "loader", job_id=j.id, batch=event.batch))
                    continue
                
                batch = event.batch
                latency = self.cache.access(batch, self.time_now)
                was_inflight = self.cache.is_inflight(batch)
                was_incache = self.cache.is_cached(batch)
                # count stats
                if latency <= self.cache.hit_time:
                    j.cache_hits += 1
                else:
                    j.cache_misses += 1

                finish_time = self.time_now + latency
                j.add_batch_to_buffer(batch, finish_time)

                if j.has_more_batches():
                    next_batch = j.find_next_batch_to_load()


                    heapq.heappush(self.event_q, Event(finish_time, "loader", job_id=j.id, batch=next_batch))
                self.timeline.append((self.time_now, j.id, "loader", next_batch.id if j.has_more_batches() else "N/A"))

            elif event.etype == "processor":
                j = self.jobs[event.job_id]

                # If already done, nothing to do
                if j.completion_time is not None:
                    j.buffer.clear()
                    continue

                # Try to process as many ready batches as possible
                if j.buffer and j.buffer[0][1] <= self.time_now:
                    batch, finish_time = j.consume_batch(self.time_now)
                    batch.record_access()
                    if batch.access_count >= self.cache.num_jobs:
                        self.cache._remove(batch, reason="all jobs done")
                    j.pop_batch_by_id(batch.id)
                    batch.in_progress = False

                    self.timeline.append((self.time_now, j.id, "processor", batch))

                    # Schedule the processor to wake up at finish_time
                    heapq.heappush(self.event_q, Event(finish_time, "processor", job_id=j.id))

                    # If this was the last batch, record completion and break
                    if not j.has_more_batches() and not j.buffer:
                        j.completion_time = finish_time
                    # Move simulated time forward for this job
                    self.time_now = finish_time
                # If no batches are ready, wait for the earliest one
                elif j.buffer and j.buffer[0][1] > self.time_now:
                    next_ready = j.buffer[0][1]
                    stall = next_ready - self.time_now
                    j.stall_time += stall
                    heapq.heappush(self.event_q, Event(next_ready, "processor", job_id=j.id))
                elif not j.buffer and not j.has_more_batches():
                    # Job is fully complete
                    j.completion_time = j.completion_time or self.time_now
                else:
                    # Buffer empty but more batches to come, just wait a bit and retry
                    heapq.heappush(self.event_q, Event(self.time_now + 0.1, "processor", job_id=j.id))

            elif event.etype == "prefetch_done":
                if event.batch:
                    self.cache.complete_prefetch(event.batch, self.time_now)
                # if self.prefetch_ptrs[event.job_id] < len(self.jobs[event.job_id].batches):
                self._launch_prefetch(event.job_id, start_time=self.time_now)
            elif event.etype == "prefetch_retry":
                j = self.jobs[event.job_id]
                if j.has_more_batches():  # only retry if still alive
                    self._launch_prefetch(event.job_id, start_time=self.time_now)

        self.logger.debug("=== Simulation End ===")

        makespan = max((j.completion_time or 0.0) for j in self.jobs.values())
        per_job_throughput = {}
        per_job_cache_hit_misses = {}
        for jid, j in self.jobs.items():
            duration = max(0.0, (j.completion_time or self.time_now) - j.start_time)
            thr = (len(j.all_batches) / duration) if duration > 0 else 0.0
            per_job_throughput[jid] = thr
            per_job_cache_hit_misses[jid] = (j.cache_hits, j.cache_misses)
        aggregate_throughput = sum(per_job_throughput.values())
        system_throughput = (sum(len(j.all_batches) for j in self.jobs.values()) / makespan) if makespan > 0 else 0.
        ideal_throughput = sum(1.0 / j.processing_speed for j in self.jobs.values())

        self.logger.debug(f"Results: makespan={makespan:.3f}, agg_thr={aggregate_throughput:.3f}, sys_thr={system_throughput:.3f}, ideal_thr={ideal_throughput:.3f}")

        return {
            "hits": sum(j.cache_hits for j in self.jobs.values()),
            "misses": sum(j.cache_misses for j in self.jobs.values()),
            "stall_time": {j.id: j.stall_time for j in self.jobs.values()},
            "job_completion_time": {j.id: j.completion_time for j in self.jobs.values()},
            "makespan": makespan,
            "per_job_throughput": per_job_throughput,
            "per_job_cache_hit_misses": per_job_cache_hit_misses,
            "aggregate_throughput": aggregate_throughput,
            "system_throughput": system_throughput,
            "max_cache_capacity_used": self.cache.max_capacity_used,
             "ideal_throughput": ideal_throughput,
        }

# ---------------- Example Usage ----------------
if __name__ == "__main__":
    # Global experiment settings
    USE_LOGGING = False
    NUM_BATCHES = 8450 * 60
    NUM_WORKERS = 1
    MAX_BUFFER_SIZE = NUM_WORKERS * 2
    START_TIME = 0.0
    DEFAULT_CAPACITY = 1545.362285714286 #approx 20% of total batches

    # Job definitions
    JOB_SPECS = {
        "MOBILENET": {"processing_speed": 0.139754972, "start_time": START_TIME},
        "RESNET18":  {"processing_speed": 0.133107307, "start_time": 5.0},
        "RESNET50":  {"processing_speed": 0.371710395, "start_time": 10.0},
        "VGG16": {"processing_speed": 0.61777919, "start_time": 20.0},
    }

    def run_and_report(policy: str, capacity: Optional[int]):        
        # Shared batch pool
        batches = [Batch(f"B{i}") for i in range(1, NUM_BATCHES + 1)]
        jobs = {
            name: Job(name, spec["start_time"], spec["processing_speed"], batches, MAX_BUFFER_SIZE)
            for name, spec in JOB_SPECS.items()
        }

        cache = Cache(
            capacity=capacity,
            hit_time=0.069172169,
            miss_time=0.400639881,
            jobs=jobs,
            policy=policy,
            log=USE_LOGGING,
        )

        sim = PrefetchSim(jobs=jobs, cache=cache, log=USE_LOGGING, num_torch_workers=NUM_WORKERS)
        results = sim.run()

        # Report results
        print(f"\n=== {policy.upper()} ===")
        print(f"Throughput: {results['aggregate_throughput']:.3f} "
              f"(ideal {results['ideal_throughput']:.3f})")
        print(f"Cache used: {results['max_cache_capacity_used']} / {cache.capacity or '∞'}")
        print(f"Total hits/misses: {results['hits']} / {results['misses']}")

        # print("Per-job throughput:")
        # for jid, thr in results["per_job_throughput"].items():
        #     print(f"  {jid:<10} {thr:.2f} (ideal {1.0 / JOB_SPECS[jid]['processing_speed']:.2f})")

        # print("Per-job cache stats:")
        # for jid, (hits, misses) in results["per_job_cache_hit_misses"].items():
        #     print(f"  {jid:<10} hits={hits}  misses={misses}")

    # ---------------- Benchmark runs ----------------
    print("\n=== Policy Sweep ===")
    for policy in ["lru", "fifo", "random", "lfu", "stall-aware"]:   # adjust list as needed
        run_and_report(policy, capacity=DEFAULT_CAPACITY)

