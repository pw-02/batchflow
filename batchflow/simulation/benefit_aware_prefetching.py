import heapq
import logging
from collections import deque
from typing import Dict, List, Tuple, Any, Optional, Set


class Event:
    __slots__ = ("time", "etype", "job_id", "batch", "worker_id")

    def __init__(self, time: float, etype: str,
                 job_id: Optional[str] = None,
                 batch: Optional[str] = None,
                 worker_id: Optional[int] = None):
        self.time = float(time)
        self.etype = etype                # "loader", "processor", "prefetch_next", "prefetch_done"
        self.job_id = job_id              # for job events
        self.batch = batch                # batch id if relevant
        self.worker_id = worker_id        # for prefetch workers

    def __lt__(self, other: "Event"):
        return self.time < other.time

    def __repr__(self) -> str:
        return f"Event(t={self.time:.3f}, type={self.etype}, job={self.job_id}, batch={self.batch}, worker={self.worker_id})"


class Job:
    def __init__(self, job_id: str, start_time: float,
                 processing_speed: float, batches: List[str]):
        self.id = job_id
        self.start_time = start_time
        self.processing_speed = processing_speed
        self.batches = batches
        self.next_batch_index = 0
        self.buffer = deque()
        self.stall_time = 0.0
        self.completion_time: Optional[float] = None
        self.next_ready_time: float = start_time

    def has_more_batches(self) -> bool:
        return self.next_batch_index < len(self.batches)

    def next_batch(self) -> str:
        return self.batches[self.next_batch_index]

    def advance_batch_index(self):
        self.next_batch_index += 1

    def add_batch_to_buffer(self, batch: str, ready_time: float):
        self.buffer.append((batch, ready_time))

    def consume_batch(self, current_time: float) -> Tuple[Optional[str], Optional[float]]:
        if not self.buffer:
            return None, None
        batch, _ = self.buffer.popleft()
        finish_time = current_time + self.processing_speed
        self.next_ready_time = finish_time
        return batch, finish_time

    def buffer_snapshot(self) -> List[Tuple[str, float]]:
        return list(self.buffer)


class CacheSim:
    def __init__(self,
                 capacity: int,
                 jobs: Dict[str, Job],
                 hit_time: float,
                 miss_time: float,
                 policy: str = "stall-aware",   # "stall-aware" or "lru"
                 prefetch_workers: int = 0,
                 prefetch_start_time: float = 0.0,
                 log: bool = False,
                 log_level: int = logging.DEBUG,
                 log_limit: Optional[int] = None,
                 log_scoring: bool = True,
                 score_log_topk: int = 10,
                 trace_jobs: Optional[Set[str]] = None,
                 trace_batches: Optional[Set[str]] = None):
        self.capacity = capacity
        self.jobs = jobs
        self.hit_time = hit_time
        self.miss_time = miss_time
        self.policy = policy
        self.prefetch_workers = prefetch_workers
        self.prefetch_start_time = prefetch_start_time

        # cache: batch -> last access time (for LRU)
        self.cache: Dict[str, float] = {}
        self.inflight_prefetch: Dict[str, float] = {}

        # events
        self.event_q: List[Event] = []
        for j in jobs.values():
            if j.has_more_batches():
                heapq.heappush(self.event_q, Event(j.start_time, "loader", job_id=j.id, batch=j.next_batch()))
                heapq.heappush(self.event_q, Event(j.start_time, "processor", job_id=j.id))
        # spawn prefetch workers
        for wid in range(self.prefetch_workers):
            heapq.heappush(self.event_q, Event(self.prefetch_start_time, "prefetch_next", worker_id=wid))

        # metrics
        self.time_now = 0.0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.timeline: List[Tuple[float, str, str, str]] = []

        # logging
        self.logger = logging.getLogger(f"CacheSim[{policy}]")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(handler)
            self.logger.propagate = False
        
        
        self.logger.setLevel(log_level if log else logging.CRITICAL)
        self.log_enabled = log
        self.log_limit = log_limit
        self.log_count = 0
        self.log_scoring = log_scoring
        self.score_log_topk = score_log_topk
        self.trace_jobs = trace_jobs
        self.trace_batches = trace_batches

        # initial snapshot
        self._log("INIT " +
                  f"cap={self.capacity} policy={self.policy} "
                  f"hit={self.hit_time} miss={self.miss_time} "
                  f"prefetch_workers={self.prefetch_workers}")
        for j in self.jobs.values():
            self._log(f"INIT JOB {j.id} start={j.start_time} ps={j.processing_speed} "
                      f"batches={len(j.batches)}")

    # ---------- logging helpers ----------
    def _trace_ok(self, job_id: Optional[str], batch: Optional[str]) -> bool:
        if self.trace_jobs and job_id and job_id not in self.trace_jobs:
            return False
        if self.trace_batches and batch and batch not in self.trace_batches:
            return False
        return True

    def _log(self, msg: str, job_id: Optional[str] = None, batch: Optional[str] = None):
        if not self.log_enabled or not self._trace_ok(job_id, batch):
            return
        if self.log_limit is not None and self.log_count >= self.log_limit:
            return
        self.logger.debug(f"[t={self.time_now:.6f}] {msg}")
        self.log_count += 1

    def _cache_str(self) -> str:
        if not self.cache:
            return "{}"
        # show up to 12 items
        keys = list(self.cache.keys())
        view = keys[:12]
        s = "{" + ", ".join(view) + ("...}" if len(keys) > 12 else "}")
        return s

    def _buffer_str(self, j: Job) -> str:
        snap = j.buffer_snapshot()
        if not snap:
            return "[]"
        parts = [f"({b},{rt:.3f})" for b, rt in snap[:6]]
        if len(snap) > 6:
            parts.append(f"...+{len(snap)-6}")
        return "[" + ", ".join(parts) + "]"

    # ---------- scoring ----------
    def stall_prevention_score(self, batch: str, *, _verbose: bool = False) -> float:
        """Distance-weighted stall-avoidance score."""
        score = 0.0
        details = []
        for j in self.jobs.values():
            if not j.has_more_batches():
                continue
            try:
                idx = j.batches.index(batch, j.next_batch_index)
            except ValueError:
                continue
            distance = idx - j.next_batch_index  # how far in this job's future
            if self.miss_time > j.processing_speed:
                contrib = (1.0 / j.processing_speed) / (1 + distance)
                score += contrib
                if _verbose:
                    details.append(f"{j.id}: dist={distance}, ps={j.processing_speed:.3f}, +{contrib:.4f}")
            elif _verbose:
                details.append(f"{j.id}: dist={distance}, ps={j.processing_speed:.3f}, +0 (miss hidden)")
        if _verbose and self.log_scoring:
            self._log(f" SCORE[{batch}]={score:.4f}  <- " + " | ".join(details))
        return score

    # ---------- eviction ----------
    def _evict_if_needed(self):
        if len(self.cache) < self.capacity:
            return
        if self.policy == "stall-aware":
            # verbose scoring for items considered for eviction
            candidates = list(self.cache.keys())
            scored = [(self.stall_prevention_score(b, _verbose=True), b) for b in candidates]
            scored.sort()  # lowest score evicted
            evict = scored[0][1]
            evict_score = scored[0][0]
            self._log(f"EVICT choose={evict} score={evict_score:.4f} cache={self._cache_str()}")
        else:  # LRU
            evict = min(self.cache, key=lambda b: self.cache[b])
            self._log(f"EVICT(LRU) choose={evict} last_access={self.cache[evict]:.6f} cache={self._cache_str()}")
        self.cache.pop(evict, None)
        self.evictions += 1

    # ---------- prefetch candidate selection ----------
    def _prefetch_candidates(self) -> List[str]:
        cands = set()
        for j in self.jobs.values():
            if j.has_more_batches():
                cands.update(j.batches[j.next_batch_index:])
        cands = [b for b in cands if b not in self.cache and b not in self.inflight_prefetch]
        return cands

    def _pick_prefetch_candidate(self) -> Optional[str]:
        candidates = self._prefetch_candidates()
        if not candidates:
            self._log("PREF_PICK no candidates")
            return None

        if self.policy == "stall-aware":
            scored = [(self.stall_prevention_score(b, _verbose=True), b) for b in candidates]
            scored.sort(reverse=True)
            if self.log_scoring:
                top_show = scored[:self.score_log_topk]
                self._log("PREF_CANDS (top scores): " +
                          ", ".join([f"{b}:{s:.4f}" for s, b in top_show]))
            best_score, best = scored[0]
            if best_score <= 0.0:
                self._log("PREF_PICK all scores <= 0 (no useful prefetch)")
                return None
            self._log(f"PREF_PICK best={best} score={best_score:.4f}")
            return best
        else:
            # LRU-style: arbitrary but log list size
            self._log(f"PREF_CANDS(LRU) count={len(candidates)}")
            return candidates[0]

    # ---------- main loop ----------
    def run(self) -> Dict[str, Any]:
        while self.event_q:
            event = heapq.heappop(self.event_q)
            self.time_now = event.time
            self._log(f"POP {event}", job_id=event.job_id, batch=event.batch)

            # If every job finished, we can stop early (prefetchers too)
            if all(j.completion_time is not None for j in self.jobs.values()):
                self._log("ALL JOBS COMPLETE -> drain stop")
                break

            if event.etype == "loader":
                j = self.jobs[event.job_id]
                if not j.has_more_batches():
                    self._log(f"SKIP loader {j.id} (no more batches)", j.id)
                    continue

                batch = event.batch
                if batch in self.cache:
                    self.hits += 1
                    load_time = self.hit_time
                    self._log(f"LOAD HIT  job={j.id} batch={batch}  cache={self._cache_str()}", j.id, batch)
                else:
                    self.misses += 1
                    load_time = self.miss_time
                    self._log(f"LOAD MISS job={j.id} batch={batch} need_insert", j.id, batch)
                    if len(self.cache) == self.capacity:
                        self._evict_if_needed()
                    self.cache[batch] = self.time_now
                    self._log(f"CACHE+ add batch={batch}  cache={self._cache_str()}", j.id, batch)

                ready = self.time_now + load_time
                j.add_batch_to_buffer(batch, ready)
                self._log(f"BUF+ job={j.id} batch={batch} ready_at={ready:.6f} "
                          f"buf={self._buffer_str(j)}", j.id, batch)

                j.advance_batch_index()
                if j.has_more_batches():
                    nxt = j.next_batch()
                    heapq.heappush(self.event_q, Event(ready, "loader", job_id=j.id, batch=nxt))
                    self._log(f"SCHED loader job={j.id} next={nxt} at={ready:.6f}", j.id, nxt)

                self.timeline.append((self.time_now, j.id, "loader", batch))

            elif event.etype == "processor":
                j = self.jobs[event.job_id]
                if j.completion_time is not None:
                    self._log(f"SKIP proc {j.id} (done)", j.id)
                    continue

                if j.buffer and j.buffer[0][1] <= self.time_now:
                    batch, finish_time = j.consume_batch(self.time_now)
                    self._log(f"PROC start job={j.id} batch={batch} "
                              f"finish_at={finish_time:.6f} buf={self._buffer_str(j)}", j.id, batch)
                    heapq.heappush(self.event_q, Event(finish_time, "processor", job_id=j.id))
                    if not j.has_more_batches() and not j.buffer:
                        j.completion_time = finish_time
                        self._log(f"DONE job={j.id} at={finish_time:.6f}", j.id)
                    self.timeline.append((self.time_now, j.id, "processor", batch))
                else:
                    if j.buffer:
                        next_ready = j.buffer[0][1]
                        why = "waiting for buffer-ready"
                    elif j.has_more_batches():
                        future_loads = [e.time for e in self.event_q if e.job_id == j.id and e.etype == "loader"]
                        next_ready = min(future_loads) if future_loads else self.time_now
                        why = "waiting for loader"
                    else:
                        j.completion_time = j.completion_time or self.time_now
                        self._log(f"DONE job={j.id} at={self.time_now:.6f}", j.id)
                        continue

                    stall = max(0.0, next_ready - self.time_now)
                    j.stall_time += stall
                    self._log(f"PROC idle job={j.id} stall=+{stall:.6f} until={next_ready:.6f} ({why})", j.id)
                    heapq.heappush(self.event_q, Event(next_ready, "processor", job_id=j.id))

            elif event.etype == "prefetch_next":
                # pick best candidate *at this moment*
                cand = self._pick_prefetch_candidate()
                if cand:
                    done_t = self.time_now + self.miss_time
                    self.inflight_prefetch[cand] = done_t
                    self._log(f"PREF start worker={event.worker_id} batch={cand} "
                              f"done_at={done_t:.6f}", batch=cand)
                    heapq.heappush(self.event_q, Event(done_t, "prefetch_done", batch=cand, worker_id=event.worker_id))
                else:
                    # no candidate: try again later (poll)
                    poll = 0.25
                    self._log(f"PREF idle worker={event.worker_id} retry_in={poll:.2f}")
                    heapq.heappush(self.event_q, Event(self.time_now + poll, "prefetch_next", worker_id=event.worker_id))

            elif event.etype == "prefetch_done":
                b = event.batch
                self.inflight_prefetch.pop(b, None)
                if b not in self.cache:
                    if len(self.cache) == self.capacity:
                        self._evict_if_needed()
                    self.cache[b] = self.time_now
                    self._log(f"CACHE+ (prefetch) batch={b} cache={self._cache_str()}", batch=b)
                self._log(f"PREF done worker={event.worker_id} batch={b}", batch=b)
                # immediately fetch another
                heapq.heappush(self.event_q, Event(self.time_now, "prefetch_next", worker_id=event.worker_id))

        # metrics
        makespan = max((j.completion_time or 0.0) for j in self.jobs.values())
        per_job_throughput = {}
        for jid, j in self.jobs.items():
            duration = max(0.0, (j.completion_time or self.time_now) - j.start_time)
            thr = (len(j.batches) / duration) if duration > 0 else 0.0
            per_job_throughput[jid] = thr
        aggregate_throughput = sum(per_job_throughput.values())
        system_throughput = (sum(len(j.batches) for j in self.jobs.values()) / makespan) if makespan > 0 else 0.0

        return {
            "policy": self.policy,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "stall_time": {j.id: j.stall_time for j in self.jobs.values()},
            "job_completion_time": {j.id: j.completion_time for j in self.jobs.values()},
            "makespan": makespan,
            "per_job_throughput": per_job_throughput,
            "aggregate_throughput": aggregate_throughput,
            "system_throughput": system_throughput,
            "timeline": self.timeline,
        }


# ---------------- Example Usage ----------------
if __name__ == "__main__":
    # logging.basicConfig(level=logging.DEBUG)
   

    num_batches = 25
    batches = [f"B{i}" for i in range(1, num_batches + 1)]
    job_specs = {
        'MOBILENET': {'processing_speed': 0.05, 'start_time': 0.0},
        'RESNET18':  {'processing_speed': 0.10, 'start_time': 0.0},
        'RESNET50':  {'processing_speed': 0.30, 'start_time': 0.0},
        'VGG16':     {'processing_speed': 0.60, 'start_time': 0.0},
    }

    for policy in ["stall-aware"]:
        jobs = {name: Job(name, spec["start_time"], spec["processing_speed"], batches)
                for name, spec in job_specs.items()}
        sim = CacheSim(
            capacity=5,
            jobs=jobs,
            hit_time=0.1,
            miss_time=2.0,
            policy=policy,
            prefetch_workers=2,
            prefetch_start_time=0.0,
            log=True,
            log_level=logging.DEBUG,
            log_limit=None,         # set an int to cap lines
            log_scoring=False,       # show per-batch score breakdowns
            score_log_topk=8,       # how many top candidates to print each pick
            trace_jobs=None,        # e.g. {"MOBILENET"} to filter logs
            trace_batches=None,     # e.g. {"B1","B2"} to filter logs
        )
        results = sim.run()
        print(f"\n=== Results ({policy.upper()}) ===")
        print("Hits:", results["hits"], "Misses:", results["misses"], "Evictions:", results["evictions"])
        print("Aggregate throughput:", results["aggregate_throughput"])
        print("System throughput:", results["system_throughput"])
        print("Stall times:", results["stall_time"])
