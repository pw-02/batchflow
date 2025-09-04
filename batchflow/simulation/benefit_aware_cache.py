import heapq
import logging
from collections import deque
from typing import Dict, List, Tuple, Any, Optional, Set


class Event:
    __slots__ = ("time", "job_id", "etype", "batch")

    def __init__(self, time: float, job_id: str, etype: str, batch: str = None):
        self.time = float(time)
        self.job_id = job_id
        self.etype = etype                # "loader" or "processor"
        self.batch = batch

    def __lt__(self, other: "Event"):
        return self.time < other.time

    def __repr__(self) -> str:
        return f"Event(t={self.time:.6f}, job={self.job_id}, type={self.etype}, batch={self.batch})"


class Job:
    def __init__(self, job_id: str, start_time: float, processing_speed: float, batches: List[str]):
        self.id = job_id
        self.start_time = start_time
        self.processing_speed = processing_speed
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
        """
        Consume one batch if available (assume it's ready now).
        Returns (batch, finish_time, stall_added). Stall is handled in the simulator.
        """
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
                 log: bool = False,
                 log_level: int = logging.DEBUG,
                 log_limit: Optional[int] = None,
                 trace_jobs: Optional[Set[str]] = None,
                 trace_batches: Optional[Set[str]] = None):
        self.capacity = capacity
        self.jobs = jobs
        self.cost_matrix = cost_matrix
        self.hit_time = hit_time
        self.miss_time = miss_time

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
        # Benefit across union of all batches
        all_batches = sorted({b for job in jobs.values() for b in job.batches})
        self.benefit = {b: sum(cost_matrix[jid][b] for jid in jobs) for b in all_batches}

        # event queue
        self.event_q: List[Event] = []
        for j in jobs.values():
            if j.has_more_batches():
                heapq.heappush(self.event_q, Event(j.start_time, j.id, "loader", j.next_batch()))
                heapq.heappush(self.event_q, Event(j.start_time, j.id, "processor"))

        # metrics
        self.time_now: float = 0.0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.total_load_cost = 0.0
        self.timeline: List[Tuple[float, str, str, str]] = []

        # initial log
        self._log(f"INIT capacity={self.capacity}, hit_time={self.hit_time}, miss_time={self.miss_time}")
        self._log(f"INIT jobs: {[repr(j) for j in jobs.values()]}")
        self._log(f"INIT benefit (first 10): {dict(list(self.benefit.items())[:10])}")

    # ---------- logging helpers ----------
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

    # ---------- cache helpers ----------
    def _evict_if_needed(self) -> Optional[Tuple[str, float]]:
        if len(self.cache) < self.capacity:
            return None
        # Evict lowest-benefit item
        evict = min(self.cache, key=lambda b: self.benefit.get(b, 0.0))
        ev_benefit = self.benefit.get(evict, 0.0)
        self.cache.remove(evict)
        self.evictions += 1
        self._log(f"EVICT  batch={evict}  benefit={ev_benefit:.6f}")
        return evict, ev_benefit

    def _buffer_str(self, job: Job) -> str:
        snap = job.buffer_snapshot()
        if not snap:
            return "[]"
        parts = [f"({b},{rt:.6f})" for b, rt in snap[:5]]
        if len(snap) > 5:
            parts.append(f"...(+{len(snap)-5} more)")
        return "[" + ", ".join(parts) + "]"

    # ---------- main loop ----------
    def run(self) -> Dict[str, Any]:
        while self.event_q:
            event = heapq.heappop(self.event_q)
            self.time_now = event.time
            j = self.jobs[event.job_id]
            self._log(f"POP    {event}", job_id=event.job_id, batch=event.batch)

            if event.etype == "loader":
                if not j.has_more_batches():
                    self._log(f"SKIP   loader (job {j.id} has no more batches)", job_id=j.id)
                    continue

                batch = event.batch
                if batch in self.cache:
                    self.hits += 1
                    load_time = self.hit_time
                    self._log(f"LOAD   HIT   job={j.id} batch={batch} load_time={load_time}", j.id, batch)
                else:
                    self.misses += 1
                    add_cost = self.cost_matrix[j.id][batch]
                    self.total_load_cost += add_cost
                    load_time = self.miss_time
                    self._log(f"LOAD   MISS  job={j.id} batch={batch} miss_cost={add_cost} load_time={load_time}", j.id, batch)
                    if len(self.cache) == self.capacity:
                        self._evict_if_needed()
                    self.cache.add(batch)
                    self._log(f"CACHE+ add    batch={batch} cache_size={len(self.cache)}", j.id, batch)

                # benefit accounting (this job will never need this batch again)
                self.benefit[batch] -= self.cost_matrix[j.id][batch]
                self._log(f"BENEF  update batch={batch} new_benefit={self.benefit[batch]:.6f}", j.id, batch)

                # batch becomes available at finish_time
                finish_time = self.time_now + load_time
                j.add_batch_to_buffer(batch, finish_time)
                self._log(f"BUF+   job={j.id} batch={batch} ready_at={finish_time:.6f} "
                          f"buffer={self._buffer_str(j)}", j.id, batch)

                # schedule next loader for this job
                j.advance_batch_index()
                if j.has_more_batches():
                    next_batch = j.next_batch()
                    heapq.heappush(self.event_q, Event(finish_time, j.id, "loader", next_batch))
                    self._log(f"SCHED  loader job={j.id} next_batch={next_batch} at={finish_time:.6f}", j.id, next_batch)

                self.timeline.append((self.time_now, j.id, "loader", batch))

            elif event.etype == "processor":
                if j.completion_time is not None:
                    self._log(f"SKIP   processor (job {j.id} already complete)", j.id)
                    continue

                # If data is ready now, consume it immediately (stall was counted if we had to wait)
                if j.buffer and j.buffer[0][1] <= self.time_now:
                    batch, finish_time, _ = j.consume_batch(self.time_now)
                    self._log(f"PROC   start  job={j.id} batch={batch} stall=0.000000 "
                              f"will_finish_at={finish_time:.6f} buffer={self._buffer_str(j)}", j.id, batch)
                    heapq.heappush(self.event_q, Event(finish_time, j.id, "processor"))
                    if not j.has_more_batches() and not j.buffer:
                        j.completion_time = finish_time
                        self._log(f"DONE   job={j.id} at={finish_time:.6f}", j.id)
                    self.timeline.append((self.time_now, j.id, "processor", batch))
                else:
                    # Determine when data will be ready
                    if j.buffer:
                        next_ready = j.buffer[0][1]
                    elif j.has_more_batches():
                        # soonest upcoming loader completion for this job
                        future_load_times = [e.time for e in self.event_q if e.job_id == j.id and e.etype == "loader"]
                        next_ready = min(future_load_times) if future_load_times else self.time_now
                    else:
                        # Nothing left to do
                        j.completion_time = j.completion_time or self.time_now
                        self._log(f"DONE   job={j.id} at={self.time_now:.6f}", j.id)
                        continue

                    # Count the wait as stall time now
                    wait = max(0.0, next_ready - self.time_now)
                    j.stall_time += wait
                    self._log(f"PROC   idle  job={j.id} waiting {wait:.6f} until {next_ready:.6f} "
                              f"buffer={self._buffer_str(j)}", j.id)

                    # Wake up exactly when the next batch is ready
                    heapq.heappush(self.event_q, Event(next_ready, j.id, "processor"))

        makespan = max((j.completion_time or 0.0) for j in self.jobs.values())
        self._log(f"END    makespan={makespan:.6f}")
        
                # --- Throughput metrics ---
        per_job_throughput = {}
        per_job_batches = {}
        per_job_duration = {}

        for jid, job in self.jobs.items():
            batches_done = len(job.batches)  # each job processes all its batches once
            duration = (job.completion_time or self.time_now) - job.start_time
            duration = max(0.0, duration)
            thr = (batches_done / duration) if duration > 0 else 0.0

            per_job_batches[jid] = batches_done
            per_job_duration[jid] = duration
            per_job_throughput[jid] = thr

        aggregate_throughput = sum(per_job_throughput.values())  # "within each job, summed together"
        total_batches_all_jobs = sum(per_job_batches.values())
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
            # New:
            "per_job_batches": per_job_batches,
            "per_job_duration": per_job_duration,
            "per_job_throughput": per_job_throughput,   # batches/sec per job
            "aggregate_throughput": aggregate_throughput,  # sum of per-job throughputs
            "system_throughput": system_throughput,        # total batches / makespan
        }



# ---------------- Example Usage ----------------
if __name__ == "__main__":
    job_specs = {
        'MOBILENET': {'processing_speed': 0.044663904, 'start_time': 0},
        'RESNET18':  {'processing_speed': 0.104419951, 'start_time': 0},
        'RESNET50':  {'processing_speed': 0.33606359,  'start_time': 0},
        'VGG16':     {'processing_speed': 0.587271165, 'start_time': 0},
    }

    num_batches = 10  # use 100 for full runs (set log=False to avoid spam)
    batches = [f"B{i}" for i in range(1, num_batches + 1)]

    jobs = {
        name: Job(name, spec["start_time"], spec["processing_speed"], batches)
        for name, spec in job_specs.items()
    }

    # Uniform costs for benefit accounting; customize if needed
    cost_matrix = {jid: {b: 1.0 for b in batches} for jid in jobs}

    sim = BenefitAwareCachePipelineSim(
        capacity=50,
        jobs=jobs,
        cost_matrix=cost_matrix,
        hit_time=0.1,
        miss_time=2.0,
        log=True,                 # toggle detailed logs
        log_level=logging.DEBUG,
        log_limit=500,            # None = unlimited
        trace_jobs=None,          # e.g., {'MOBILENET','RESNET18'}
        trace_batches=None,       # e.g., {'B1','B2'}
    )

    results = sim.run()

    print("\n=== Simulation Summary ===")
    print("Hits:", results["hits"])
    print("Misses:", results["misses"])
    print("Evictions:", results["evictions"])
    print("Total load cost:", results["total_load_cost"])

    print("Makespan:", results["makespan"])
    print("Stall times per job:")
    for jid, t in results["stall_time"].items():
        print(f"  {jid}: {t:.6f}")
    print("Completion times per job:")
    for jid, t in results["job_completion_time"].items():
        print(f"  {jid}: {t:.6f}")
    print("\n=== Throughput ===")
    print("Per-job throughput (batches/sec):")
    for jid, thr in results["per_job_throughput"].items():
        print(f"  {jid}: {thr:.6f}")
    print(f"Aggregate throughput (sum of per-job): {results['aggregate_throughput']:.6f}")
    print("Aggregate time (all jobs):", sum(results["per_job_duration"].values()))
    print(f"System throughput (total batches / makespan): {results['system_throughput']:.6f}")

