import heapq
import logging
from collections import deque, OrderedDict
from typing import Dict, List, Tuple, Any, Optional, Set


class Event:
    __slots__ = ("time", "job_id", "etype", "batch")
    def __init__(self, time: float, job_id: str, etype: str, batch: str = None):
        self.time = float(time)
        self.job_id = job_id         # job id or "PREFETCH"
        self.etype = etype           # "loader", "processor", "prefetch_done"
        self.batch = batch
    def __lt__(self, other: "Event"):
        return self.time < other.time
    def __repr__(self) -> str:
        return f"Event(t={self.time:.6f}, job={self.job_id}, type={self.etype}, batch={self.batch})"


class Job:
    def __init__(self, job_id: str, start_time: float, processing_speed: float, batches: List[str]):
        self.id = job_id
        self.start_time = start_time
        self.processing_speed = processing_speed  # sec/batch
        self.batches = batches
        self.next_batch_index = 0
        self.buffer = deque()   # holds (batch, ready_time)
        self.stall_time = 0.0
        self.completion_time: Optional[float] = None

    def has_more_batches(self) -> bool:
        return self.next_batch_index < len(self.batches)
    def next_batch(self) -> str:
        return self.batches[self.next_batch_index]
    def advance_batch_index(self):
        self.next_batch_index += 1
    def add_batch_to_buffer(self, batch: str, ready_time: float):
        self.buffer.append((batch, ready_time))
    def consume_batch(self, current_time: float) -> Tuple[Optional[str], Optional[float], float]:
        if not self.buffer:
            return None, None, 0.0
        batch, _ready_time = self.buffer.popleft()
        finish_time = current_time + self.processing_speed
        return batch, finish_time, 0.0
    def buffer_snapshot(self) -> List[Tuple[str, float]]:
        return list(self.buffer)
    def __repr__(self) -> str:
        return (f"Job(id={self.id}, start={self.start_time}, pspeed={self.processing_speed}, "
                f"next_idx={self.next_batch_index}, buffer_len={len(self.buffer)})")


class BenefitAwareCachePipelineSim:
    def __init__(self,
                 capacity: int,
                 jobs: Dict[str, Job],
                 cost_matrix: Dict[str, Dict[str, float]],
                 hit_time: float,
                 miss_time: float,
                 *,
                 # Policies
                 policy_mode: str = "stall",  # "stall" | "benefit" | "lru"
                 # Prefetch knobs
                 prefetch_workers: int = 0,
                 prefetch_ahead: int = 0,
                 prefetch_start_time: float = 0.0,
                 # Logging knobs
                 log: bool = False,
                 log_level: int = logging.DEBUG,
                 log_limit: Optional[int] = None,
                 trace_jobs: Optional[Set[str]] = None,
                 trace_batches: Optional[Set[str]] = None):
        self.capacity = int(capacity)
        self.jobs = jobs
        self.cost_matrix = cost_matrix
        self.hit_time = float(hit_time)
        self.miss_time = float(miss_time)

        # policy
        self.policy_mode = policy_mode.lower()
        assert self.policy_mode in {"stall", "benefit", "lru"}

        # prefetch config
        self.prefetch_workers = int(prefetch_workers)
        self.prefetch_ahead = int(prefetch_ahead)
        self.prefetch_start_time = float(prefetch_start_time)

        # logging
        self.log_enabled = log
        self.log_limit = log_limit
        self.log_count = 0
        self.trace_jobs = trace_jobs
        self.trace_batches = trace_batches
        self.logger = logging.getLogger("benefit_cache_sim")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(handler)
        self.logger.setLevel(log_level if log else logging.CRITICAL)

        # cache state
        self.cache: Set[str] = set()
        self.all_batches = list(next(iter(jobs.values())).batches)
        self.benefit = {b: sum(cost_matrix[jid][b] for jid in jobs) for b in self.all_batches}

        # LRU support (for baseline)
        self.lru = OrderedDict()

        # prefetch state
        self.active_prefetch: Dict[str, float] = {}   # batch -> completion_time
        self.prefetch_ptr: int = 0                    # used by simple FIFO prefetcher (benefit/LRU)
        # event queue
        self.event_q: List[Event] = []
        for j in jobs.values():
            if j.has_more_batches():
                heapq.heappush(self.event_q, Event(j.start_time, j.id, "loader", j.next_batch()))
                heapq.heappush(self.event_q, Event(j.start_time, j.id, "processor"))
        if self.prefetch_workers > 0 and self.prefetch_ahead > 0:
            heapq.heappush(self.event_q, Event(self.prefetch_start_time, "PREFETCH", "prefetch_done", None))

        # metrics
        self.time_now: float = 0.0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.total_load_cost = 0.0
        self.timeline: List[Tuple[float, str, str, str]] = []

        self._log(f"INIT cap={self.capacity} hit={self.hit_time} miss={self.miss_time} "
                  f"policy={self.policy_mode} prefetch(w={self.prefetch_workers}, ahead={self.prefetch_ahead})")

    # -------- logging helpers --------
    def _trace_ok(self, job_id: Optional[str], batch: Optional[str]) -> bool:
        if self.trace_jobs and job_id and job_id not in self.trace_jobs:
            return False
        if self.trace_batches and batch and batch not in self.trace_batches:
            return False
        return True
    def _log(self, msg: str, job_id: Optional[str] = None, batch: Optional[str] = None):
        if not self.log_enabled:
            return
        if not self._trace_ok(job_id, batch):
            return
        if self.log_limit is not None and self.log_count >= self.log_limit:
            return
        prefix = f"[t={self.time_now:.6f}] "
        self.logger.debug(prefix + msg)
        self.log_count += 1

    # -------- common helpers --------
    def _buffer_str(self, job: Job) -> str:
        snap = job.buffer_snapshot()
        if not snap:
            return "[]"
        parts = [f"({b},{rt:.4f})" for b, rt in snap[:5]]
        if len(snap) > 5:
            parts.append(f"...(+{len(snap)-5})")
        return "[" + ", ".join(parts) + "]"

    # -------- LRU helpers --------
    def _touch_lru(self, b: str):
        if b in self.lru:
            self.lru.move_to_end(b)
        else:
            self.lru[b] = None
            self.lru.move_to_end(b)

    # -------- stall-aware scoring --------
    def _predict_t_need(self, j: Job, batch_index: int) -> float:
        # Simple proxy: current time + remaining batches until idx * processing time
        dist = max(0, batch_index - j.next_batch_index)
        return max(self.time_now, j.start_time) + dist * j.processing_speed
    def _t_avail_without_action(self, b: str) -> float:
        if b in self.cache:
            return self.time_now + self.hit_time
        if b in self.active_prefetch:
            return self.active_prefetch[b]
        return self.time_now + self.miss_time
    def _stall_score(self, b: str) -> float:
        """Expected weighted stall saved if 'b' is resident in cache on time."""
        t_avail = self._t_avail_without_action(b)
        idx = self.all_batches.index(b)
        saved = 0.0
        for j in self.jobs.values():
            if idx < j.next_batch_index:  # job already past it
                continue
            w = 1.0 / max(1e-9, j.processing_speed)  # faster job -> larger weight
            t_need = self._predict_t_need(j, idx)
            stall = max(0.0, t_avail - t_need)
            saved += w * stall
        return saved

    # -------- eviction/admission by policy --------
    def _evict_one(self):
        """Evict 1 item using the active policy."""
        if len(self.cache) < self.capacity:
            return
        if self.policy_mode == "lru":
            # LRU: first key in OrderedDict
            if not self.lru:
                return
            victim = next(iter(self.lru))
            self.lru.pop(victim, None)
            self.cache.remove(victim)
            self.evictions += 1
            self._log(f"EVICT(LRU) {victim}")
            return

        if self.policy_mode == "benefit":
            # smallest benefit
            victim = min(self.cache, key=lambda b: self.benefit.get(b, 0.0))
            self.cache.remove(victim)
            self.lru.pop(victim, None)
            self.evictions += 1
            self._log(f"EVICT(benefit) {victim} score={self.benefit.get(victim,0.0):.6f}")
            return

        # stall-aware: evict lowest stall score
        worst, worst_score = None, float("inf")
        for b in self.cache:
            s = self._stall_score(b)
            if s < worst_score:
                worst, worst_score = b, s
        if worst is not None:
            self.cache.remove(worst)
            self.lru.pop(worst, None)
            self.evictions += 1
            self._log(f"EVICT(stall) {worst} score={worst_score:.6f}")

    def _admit(self, b: str) -> bool:
        """Admission guard for stall/benefit; LRU always admits if space."""
        if b in self.cache:
            return True
        if len(self.cache) < self.capacity:
            self.cache.add(b)
            self._touch_lru(b)
            return True

        if self.policy_mode == "lru":
            self._evict_one()
            if len(self.cache) < self.capacity:
                self.cache.add(b)
                self._touch_lru(b)
                return True
            return False

        # Compare against worst resident
        if self.policy_mode == "benefit":
            worst = min(self.cache, key=lambda x: self.benefit.get(x, 0.0))
            new_score = self.benefit.get(b, 0.0)
            if new_score > self.benefit.get(worst, 0.0) + 1e-9:
                self.cache.remove(worst); self.lru.pop(worst, None); self.evictions += 1
                self.cache.add(b); self._touch_lru(b)
                self._log(f"ADMIT benefit: evict {worst} -> add {b}")
                return True
            else:
                self._log(f"ADMIT- benefit reject {b}")
                return False

        # stall-aware
        worst, worst_score = None, float("inf")
        for x in self.cache:
            s = self._stall_score(x)
            if s < worst_score:
                worst, worst_score = x, s
        new_score = self._stall_score(b)
        if new_score > worst_score + 1e-9:
            self.cache.remove(worst); self.lru.pop(worst, None); self.evictions += 1
            self.cache.add(b); self._touch_lru(b)
            self._log(f"ADMIT stall: evict {worst}(s={worst_score:.4f}) -> add {b}(s={new_score:.4f})")
            return True
        else:
            self._log(f"ADMIT- stall reject {b} (s={new_score:.4f} <= {worst_score:.4f})")
            return False

    # -------- prefetchers --------
    def _launch_prefetches(self):
        """Policy-driven prefetch selection."""
        if self.prefetch_workers <= 0 or self.prefetch_ahead <= 0:
            return
        # window of interest
        min_next = min(j.next_batch_index for j in self.jobs.values())
        max_idx = min(len(self.all_batches) - 1, min_next + self.prefetch_ahead)

        # Build candidate list
        cands = []
        for idx in range(min_next, max_idx + 1):
            b = self.all_batches[idx]
            if (b in self.cache) or (b in self.active_prefetch):
                continue
            # score by policy
            if self.policy_mode == "stall":
                s = self._stall_score(b)
                if s <= 0:  # skip low impact
                    continue
                cands.append((s, b))
            elif self.policy_mode == "benefit":
                cands.append((self.benefit.get(b, 0.0), b))
            else:  # lru
                # LRU prefetch in-order
                cands.append((-(idx - min_next), b))  # simple in-window priority

        # Sort: high score first
        cands.sort(reverse=True)
        slots = self.prefetch_workers - len(self.active_prefetch)
        for score, b in cands[:max(0, slots)]:
            # Admission guard (pre-admit so we evict now if needed)
            admitted = self._admit(b) if self.policy_mode in {"stall", "benefit"} else True
            if not admitted:
                continue
            done_t = self.time_now + self.miss_time
            self.active_prefetch[b] = done_t
            self._log(f"PREF start batch={b} score={score:.6f} done_at={done_t:.6f}", "PREFETCH", b)
            heapq.heappush(self.event_q, Event(done_t, "PREFETCH", "prefetch_done", b))

    # -------- main loop --------
    def run(self) -> Dict[str, Any]:
        while self.event_q:
            event = heapq.heappop(self.event_q)
            self.time_now = event.time
            self._log(f"POP {event}", event.job_id, event.batch)

            if event.etype == "loader":
                j = self.jobs[event.job_id]
                if not j.has_more_batches():
                    self._launch_prefetches(); continue

                b = event.batch
                # Coalesce with in-flight prefetch
                if b in self.cache:
                    self.hits += 1
                    load_time = self.hit_time
                    self._touch_lru(b)
                    self._log(f"LOAD HIT job={j.id} b={b}")
                elif b in self.active_prefetch:
                    remaining = max(0.0, self.active_prefetch[b] - self.time_now)
                    load_time = remaining + self.hit_time
                    self.hits += 1
                    self._touch_lru(b)
                    self._log(f"LOAD COALESCE job={j.id} b={b} remaining={remaining:.4f}")
                else:
                    # true miss: admit/evict as needed
                    if len(self.cache) == self.capacity:
                        self._evict_one()
                    if b not in self.cache:
                        self.cache.add(b)
                        self._touch_lru(b)
                    self.misses += 1
                    self.total_load_cost += self.cost_matrix[j.id][b]
                    load_time = self.miss_time
                    self._log(f"LOAD MISS job={j.id} b={b}")

                # benefit consumption (keep original semantics)
                self.benefit[b] -= self.cost_matrix[j.id][b]

                ready = self.time_now + load_time
                j.add_batch_to_buffer(b, ready)
                self._log(f"BUF+ job={j.id} b={b} ready={ready:.4f} buf={self._buffer_str(j)}", j.id, b)

                j.advance_batch_index()
                if j.has_more_batches():
                    next_b = j.next_batch()
                    heapq.heappush(self.event_q, Event(ready, j.id, "loader", next_b))
                self.timeline.append((self.time_now, j.id, "loader", b))
                self._launch_prefetches()

            elif event.etype == "processor":
                j = self.jobs[event.job_id]
                if j.completion_time is not None:
                    self._launch_prefetches(); continue

                if j.buffer and j.buffer[0][1] <= self.time_now:
                    b, finish, _ = j.consume_batch(self.time_now)
                    heapq.heappush(self.event_q, Event(finish, j.id, "processor"))
                    if not j.has_more_batches() and not j.buffer:
                        j.completion_time = finish
                        self._log(f"DONE job={j.id} at={finish:.4f}", j.id)
                    self.timeline.append((self.time_now, j.id, "processor", b))
                else:
                    if j.buffer:
                        next_ready = j.buffer[0][1]
                    elif j.has_more_batches():
                        future_loads = [e.time for e in self.event_q if e.job_id == j.id and e.etype == "loader"]
                        next_ready = min(future_loads) if future_loads else self.time_now
                    else:
                        j.completion_time = j.completion_time or self.time_now
                        self._launch_prefetches()
                        continue
                    wait = max(0.0, next_ready - self.time_now)
                    j.stall_time += wait
                    self._log(f"PROC idle job={j.id} wait={wait:.4f} until {next_ready:.4f}", j.id)
                    heapq.heappush(self.event_q, Event(next_ready, j.id, "processor"))
                self._launch_prefetches()

            else:  # prefetch_done
                if event.batch is None:
                    self._log("PREF kick", "PREFETCH")
                    self._launch_prefetches()
                else:
                    b = event.batch
                    # admit to cache if not already (guard for LRU or if evicted mid-flight)
                    if b in self.active_prefetch:
                        self.active_prefetch.pop(b, None)
                        if b not in self.cache:
                            if len(self.cache) == self.capacity:
                                self._evict_one()
                            if b not in self.cache:  # may fail if policy rejected
                                self.cache.add(b)
                                self._touch_lru(b)
                        self._log(f"PREF done b={b} -> cached={b in self.cache}", "PREFETCH", b)
                    self._launch_prefetches()

        makespan = max((j.completion_time or 0.0) for j in self.jobs.values())

        # Throughput metrics
        per_job_throughput, per_job_batches, per_job_duration = {}, {}, {}
        for jid, job in self.jobs.items():
            batches_done = len(job.batches)
            duration = max(0.0, (job.completion_time or self.time_now) - job.start_time)
            thr = (batches_done / duration) if duration > 0 else 0.0
            per_job_batches[jid] = batches_done
            per_job_duration[jid] = duration
            per_job_throughput[jid] = thr

        total_batches_all_jobs = sum(per_job_batches.values())
        aggregate_throughput = sum(per_job_throughput.values())
        system_throughput = (total_batches_all_jobs / makespan) if makespan > 0 else 0.0

        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "total_load_cost": self.total_load_cost,
            "stall_time": {j.id: j.stall_time for j in self.jobs.values()},
            "job_completion_time": {j.id: j.completion_time for j in self.jobs.values()},
            "makespan": makespan,
            "timeline": self.timeline,
            "per_job_batches": per_job_batches,
            "per_job_duration": per_job_duration,
            "per_job_throughput": per_job_throughput,
            "aggregate_throughput": aggregate_throughput,
            "system_throughput": system_throughput,
        }


# ---------------- Example Usage ----------------
if __name__ == "__main__":
    # Workload
    job_specs = {
        'MOBILENET': {'processing_speed': 0.044663904, 'start_time': 0.5},
        'RESNET18':  {'processing_speed': 0.104419951, 'start_time': 0.5},
        'RESNET50':  {'processing_speed': 0.33606359,  'start_time': 0.5},
        'VGG16':     {'processing_speed': 0.587271165, 'start_time': 0.5},
    }
    num_batches = 100
    batches = [f"B{i}" for i in range(1, num_batches + 1)]
    jobs = {name: Job(name, spec["start_time"], spec["processing_speed"], batches)
            for name, spec in job_specs.items()}
    cost_matrix = {jid: {b: 1.0 for b in batches} for jid in jobs}

    # Tight cache to make policy matter
    capacity = 24
    sim = BenefitAwareCachePipelineSim(
        capacity=capacity,
        jobs=jobs,
        cost_matrix=cost_matrix,
        hit_time=0.05,
        miss_time=0.20,
        policy_mode="stall",          # <-- switch: "stall" | "benefit" | "lru"
        prefetch_workers=4,
        prefetch_ahead=16,
        prefetch_start_time=0.0,
        log=False,                    # set True for trace
        log_level=logging.INFO,
        log_limit=400,
    )

    results = sim.run()

    print("\n=== Simulation Summary ===")
    print("Policy:", sim.policy_mode)
    print("Hits:", results["hits"], " Misses:", results["misses"], " Evictions:", results["evictions"])
    print("Makespan:", f"{results['makespan']:.4f}")
    print("\nPer-job throughput (batches/sec):")
    for jid, thr in results["per_job_throughput"].items():
        print(f"  {jid}: {thr:.6f}")
    print("Aggregate throughput (sum per-job):", f"{results['aggregate_throughput']:.6f}")
    print("System throughput (total / makespan):", f"{results['system_throughput']:.6f}")
    print("\nStall times per job:")
    for jid, t in results["stall_time"].items():
        print(f"  {jid}: {t:.6f}")
