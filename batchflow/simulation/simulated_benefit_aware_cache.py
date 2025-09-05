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


# ---------------- Job ----------------
class Job:
    def __init__(self, job_id: str, start_time: float,
                 processing_speed: float, batches: List[str], max_buffer_size: int):
        self.id = job_id
        self.start_time = start_time
        self.processing_speed = processing_speed  # seconds per batch
        self.pending_batches = batches
        # self.next_batch_index = 0
        self.buffer = deque()
        self.stall_time = 0.0
        self.completion_time: Optional[float] = None
        self.next_ready_time: float = start_time
        self.max_queue = max_buffer_size  # max number of prefetched batches in buffer
        self.cache_hits = 0
        self.cache_misses = 0
        self.logger = logging.getLogger(f"Job-{self.id}")

    def has_more_batches(self) -> bool:
        return self.next_batch_index < len(self.batches)

    def next_batch(self) -> str:
        return self.batches[self.next_batch_index]

    def advance_batch_index(self):
        self.logger.debug(f"[{self.id}] Advance batch index {self.next_batch_index} -> {self.next_batch_index + 1}")
        self.next_batch_index += 1

    def add_batch_to_buffer(self, batch: str, ready_time: float):
        self.buffer.append((batch, ready_time))
        self.logger.debug(f"[{self.id}] Added batch {batch} to buffer (ready@{ready_time:.3f}), buffer_size={len(self.buffer)}")

    def consume_batch(self, current_time: float) -> Tuple[Optional[str], Optional[float]]:
        if not self.buffer:
            self.logger.debug(f"[{self.id}] Tried to consume but buffer empty")
            return None, None
        batch, _ = self.buffer.popleft()
        finish_time = current_time + self.processing_speed
        self.next_ready_time = finish_time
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
        self.usage_remaining: Dict[str, int] = {}
        self.insert_time: Dict[str, float] = {}
        self.freq: Dict[str, int] = {}  # access frequency (for LFU)
        # Precompute batch positions for deadline-aware eviction
        self.batch_positions = {
            jid: {batch: idx for idx, batch in enumerate(j.batches)}
            for jid, j in self.job_map.items()
        }

        self.logger = logging.getLogger("Cache")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.DEBUG if log else logging.CRITICAL)

    def is_cached(self, batch: str) -> bool:
        return batch in self.store

    def is_inflight(self, batch: str) -> bool:
        return batch in self.inflight

    def mark_inflight(self, batch: str, ready_time: float):
        self.inflight[batch] = ready_time
        self.logger.debug(f"[CACHE] Inflight {batch} -> ready@{ready_time:.3f}")

    def complete_prefetch(self, batch: str, now: float):
        self.inflight.pop(batch, None)
        if self.capacity is not None and len(self.store) >= self.capacity:
            if self.policy == "no-evict":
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

                print(f"[CACHE] Incoming {batch} (score={incoming_score:.3f}) vs Worst {worst} (score={worst_score:.3f})")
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
        self.usage_remaining.setdefault(batch, self.num_jobs)
        self.last_access[batch] = now
        self.insert_time[batch] = now
        self.freq[batch] = 0
        self.max_capacity_used = max(self.max_capacity_used, len(self.store))
        self.logger.debug(f"[CACHE] Commit {batch} at t={now:.3f} (remaining={self.usage_remaining[batch]})")
    
     
    def _remove(self, batch: str, reason: str):
        if batch in self.store:
            self.store.remove(batch)
        self.last_access.pop(batch, None)
        self.insert_time.pop(batch, None)
        self.usage_remaining.pop(batch, None)
        self.freq.pop(batch, None)
        self.logger.debug(f"[CACHE] Evict {batch} ({reason})")
    
        # ---------------- Eviction ----------------
    def evict(self, now: float):
        if not self.store:
            return
        worst = self._find_worst(now)
        self._remove(worst, reason=f"policy={self.policy}")


    def access(self, batch: str, now: float) -> float:
        if batch  == "B9":
            pass

        if batch in self.store:
            self.last_access[batch] = now
            self.freq[batch] += 1

            self.logger.debug(f"[CACHE] Access {batch} at t={now:.3f}, remaining={self.usage_remaining[batch]}")
           
            # auto-evict if no one needs it anymore
            if self.usage_remaining[batch] <= 0:
                self._remove(batch, reason="all jobs done")
            return self.hit_time
        
        elif batch in self.inflight:
            wait = max(0.0, self.inflight[batch] - now)
            self.logger.debug(f"[CACHE] Access inflight {batch} at t={now:.3f}, wait={wait:.3f}")
            return  wait
        else:
            ready_time = now + self.miss_time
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
            elif self.policy == "job-aware":
                return min(self.store, key=lambda b: self.usage_remaining.get(b, 0))
            elif self.policy == "stall-aware":
                return min(self.store, key=lambda b: self._stall_benefit(b, now))
            elif self.policy == "deadline-aware":
                return min(self.store, key=lambda b: self._deadline_score(b, now))
            else:
                return min(self.store)  # fallback
    
    def _score(self, batch: str, now: float) -> float:
        """Scoring function for admission control."""
        if self.policy == "job-aware":
            return self.usage_remaining.get(batch, 0)
        elif self.policy == "stall-aware":
            return self._stall_benefit(batch, now)
        elif self.policy == "deadline-aware":
            return -self._deadline_score(batch, now)  # smaller deadline = higher priority
        else:
            return 1.0  # default
    
    def _stall_benefit(
        self, b: str, now: float, alpha: float = 1.0, beta: float = 0.0, gamma: float = 0.0
    ) -> float:
        """
        Compute the benefit of keeping batch `b` in the cache.
        - Higher = more valuable
        - alpha: fast jobs get higher weight
        - beta: batches needed sooner get higher weight (urgency)
        - gamma: batches shared across jobs get bonus
        """
        if b == "B9":
            pass
        # How many jobs still need this batch
        jobs_needing_b = [
            j for j in self.job_map.values()
            if b in j.batches[j.next_batch_index:]
        ]
        rem = len(jobs_needing_b)
        if rem == 0:
            return 0.0

        max_inv_speed = max(1.0 / j.processing_speed for j in self.job_map.values())
        benefit = 0.0

        for j in jobs_needing_b:
            # Stall sensitivity: fast jobs get more weight
            stall_norm = (1.0 / j.processing_speed) / max_inv_speed

            try:
                dist = j.batches.index(b, j.next_batch_index) - j.next_batch_index
            except ValueError:
                continue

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
            if b in j.batches[j.next_batch_index:]:
                idx = j.batches.index(b)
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
                    batch = j.next_batch()
                    j.advance_batch_index()  # <-- advance here so next worker gets next batch
                    heapq.heappush(self.event_q, Event(j.start_time, "loader", job_id=j.id, batch=batch))
            heapq.heappush(self.event_q, Event(j.start_time, "processor", job_id=j.id))


    def _launch_prefetch(self, jid: str, start_time: float, lookahead: int = 1000):
        j = self.jobs[jid]
        demand = 1.0 / j.processing_speed
        n_concurrent = math.ceil(demand * self.cache.miss_time) + 2 #buffer

        #ensure the next n_concurrent batches are prefetched
        end = min(len(j.batches), j.next_batch_index + n_concurrent)

        # Bound the slice to next_batch_index + lookahead
        for b in j.batches[j.next_batch_index:end]:
            if not (self.cache.is_cached(b) or self.cache.is_inflight(b)):
                finish_t = start_time + self.cache.miss_time
                self.cache.mark_inflight(b, finish_t)
                heapq.heappush(
                    self.event_q,
                    Event(finish_t, "prefetch_done", job_id=jid, batch=b),
                )
                self.logger.debug(f"[{jid}] Prefetch launched {b}, finish@{finish_t:.3f}")
                return  # stop after launching one batch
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
                    next_batch = j.next_batch()
                    j.advance_batch_index()

                    heapq.heappush(self.event_q, Event(finish_time, "loader", job_id=j.id, batch=next_batch))
                self.timeline.append((self.time_now, j.id, "loader", j.next_batch() if j.has_more_batches() else "N/A"))

            elif event.etype == "processor":
                j = self.jobs[event.job_id]

                # If already done, nothing to do
                if j.completion_time is not None:
                    j.buffer.clear()
                    continue

                # Try to process as many ready batches as possible
                if j.buffer and j.buffer[0][1] <= self.time_now:
                    batch, finish_time = j.consume_batch(self.time_now)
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
            thr = (len(j.batches) / duration) if duration > 0 else 0.0
            per_job_throughput[jid] = thr
            per_job_cache_hit_misses[jid] = (j.cache_hits, j.cache_misses)
        aggregate_throughput = sum(per_job_throughput.values())
        system_throughput = (sum(len(j.batches) for j in self.jobs.values()) / makespan) if makespan > 0 else 0.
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

    use_logging = False
    num_batches = 500
    num_torch_workers = 2
    max_buffer_size = num_torch_workers * 2
    batches = [f"B{i}" for i in range(1, num_batches + 1)]
    start_time = 2.1
    cache_capacity = 50

    job_specs = {
        'MOBILENET': {'processing_speed': 0.05, 'start_time': start_time},
        # 'RESNET18':  {'processing_speed': 0.10, 'start_time': start_time},
        # 'RESNET50':  {'processing_speed': 0.30, 'start_time': start_time},
        'VGG16':     {'processing_speed': 0.60, 'start_time': start_time},
    }

    def run_and_report(policy: str, capacity: Optional[int], label: str):
        jobs = {
            name: Job(name, spec["start_time"], spec["processing_speed"], batches, max_buffer_size)
            for name, spec in job_specs.items()
        }

        cache = Cache(
            capacity=capacity,
            hit_time=0.1,
            miss_time=2.0,
            jobs=jobs,
            policy=policy,
            log=False,
        )

        sim = PrefetchSim(jobs=jobs, cache=cache, log=False, num_torch_workers=num_torch_workers)
        results = sim.run()

        print(f"\n=== {label.upper()} ===")
        print(f"Throughput: {results['aggregate_throughput']:.3f} "
            f"(ideal {results['ideal_throughput']:.3f})")
        print(f"Cache used: {results['max_cache_capacity_used']} / {cache.capacity or '∞'}")
        print(f"Total hits/misses: {results['hits']} / {results['misses']}")
        print("Per-job throughput:")
        for jid, thr in results["per_job_throughput"].items():
            print(f"  {jid:<10} {thr:.2f}")
        print("Per-job cache stats:")
        for jid, (hits, misses) in results["per_job_cache_hit_misses"].items():
            print(f"  {jid:<10} hits={hits}  misses={misses}")

    # ---------------- Benchmark runs ----------------
    print("\n=== Policy Sweep ===")
    # for policy in ["lru", "fifo", "no-evict", "stall-aware"]:
    # for policy in ["lru", "stall-aware"]:
    for policy in ["stall-aware"]:
        run_and_report(policy=policy, capacity=cache_capacity, label=policy.upper())

    # print("\n=== Capacity Sweep (sufficient capacity) ===")
    # for cache_capacity in [num_batches]:
    #     run_and_report(policy="no-evict", capacity=cache_capacity, label=f"CAP=TotalBatches={cache_capacity}")
