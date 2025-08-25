from dataclasses import dataclass
from typing import Dict, List, Set, Optional
import heapq
import random
import numpy as np
import pandas as pd

# -------------------------- Core Simulation Types --------------------------

@dataclass
class JobConfig:
    job_id: int
    compute_time: float   # time to compute one batch
    gen_time: float       # time to generate one batch on miss (stall time avoided by hit)
    order: List[int]      # permutation of batch IDs for this job


@dataclass
class JobState:
    job_id: int
    idx: int = 0
    completed: int = 0
    hits: int = 0
    total_stall: float = 0.0
    total_compute: float = 0.0
    last_finish_time: float = 0.0


@dataclass
class CacheItem:
    batch_id: int
    last_access_time: float = 0.0  # for LRU
    inserted_at: float = 0.0       # for stats
    hit_count: int = 0


class Cache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.items: Dict[int, CacheItem] = {}

    def __contains__(self, batch_id: int) -> bool:
        return batch_id in self.items

    def size(self) -> int:
        return len(self.items)

    def touch(self, batch_id: int, t: float):
        if batch_id in self.items:
            self.items[batch_id].last_access_time = t

    def insert(self, batch_id: int, t: float):
        self.items[batch_id] = CacheItem(batch_id=batch_id, last_access_time=t, inserted_at=t)

    def evict(self, batch_id: int):
        if batch_id in self.items:
            del self.items[batch_id]

    def resident_ids(self) -> List[int]:
        return list(self.items.keys())

    def get(self, batch_id: int) -> Optional[CacheItem]:
        return self.items.get(batch_id, None)


# -------------------------- Eviction Policies --------------------------

class PolicyBase:
    name: str = "base"

    def on_access(self, cache: Cache, batch_id: int, t: float):
        cache.touch(batch_id, t)

    def choose_evict(self, cache: Cache, t: float, context: dict) -> int:
        raise NotImplementedError

    # NEW: optional prefetch hook (no-op by default)
    def prefetch(self, cache: Cache, t: float, context: dict):
        return


class RandomEvict(PolicyBase):
    name = "Random"
    def choose_evict(self, cache: Cache, t: float, context: dict) -> int:
        return random.choice(cache.resident_ids())


class LRUEvict(PolicyBase):
    name = "LRU"
    def choose_evict(self, cache: Cache, t: float, context: dict) -> int:
        return min(cache.items.values(), key=lambda it: it.last_access_time).batch_id


class RemainingUsesEvict(PolicyBase):
    name = "RemainingUses"
    def choose_evict(self, cache: Cache, t: float, context: dict) -> int:
        remaining_jobs: Dict[int, Set[int]] = context["remaining_jobs"]
        return min(
            cache.resident_ids(),
            key=lambda bid: (len(remaining_jobs.get(bid, set())), cache.get(bid).last_access_time)
        )


class ScoreBasedEvict(PolicyBase):
    def __init__(self, objective: str, alpha: float = 1.0, beta: float = 1.0):
        self.objective = objective
        self.name = f"Score-{objective}"
        self.alpha = alpha
        self.beta = beta

    def _weights(self, context: dict) -> Dict[int, float]:
        jobs_state: Dict[int, JobState] = context["jobs_state"]
        N = context["dataset_size"]
        if self.objective == "throughput":
            return {jid: 1.0 for jid in jobs_state}
        elif self.objective == "makespan":
            max_completed = max(st.completed for st in jobs_state.values())
            return {
                jid: 1.0 + self.alpha * (max_completed - st.completed) / max(1, N)
                for jid, st in jobs_state.items()
            }
        elif self.objective == "fairness":
            avg_hits = np.mean([st.hits for st in jobs_state.values()]) if jobs_state else 0.0
            denom = max(1.0, avg_hits)
            return {
                jid: 1.0 + self.beta * max(0.0, (avg_hits - st.hits)) / denom
                for jid, st in jobs_state.items()
            }
        else:
            return {jid: 1.0 for jid in jobs_state}

    def _score(self, batch_id: int, context: dict) -> float:
        remaining_jobs: Dict[int, Set[int]] = context["remaining_jobs"]
        jobs_state: Dict[int, JobState] = context["jobs_state"]
        jobs_cfg: Dict[int, JobConfig] = context["jobs_cfg"]
        weights = self._weights(context)
        score = 0.0
        for jid in remaining_jobs.get(batch_id, set()):
            score += jobs_cfg[jid].gen_time * weights.get(jid, 1.0)
        return score

    def choose_evict(self, cache: Cache, t: float, context: dict) -> int:
        return min(cache.resident_ids(), key=lambda bid: self._score(bid, context))


class ScoreOracleEvict(PolicyBase):
    name = "Oracle-Score"

    def __init__(self, jobs_cfg, jobs_orders, objective="throughput", discount=True):
        """
        jobs_cfg: dict of job_id -> JobConfig
        jobs_orders: dict of job_id -> full batch order list
        objective: scoring objective ("throughput", "makespan", etc.)
        discount: if True, weight future benefits less the farther they are
        """
        self.jobs_cfg = jobs_cfg
        self.jobs_orders = jobs_orders
        self.objective = objective
        self.discount = discount

    def _future_score(self, batch_id, context):
        jobs_state = context["jobs_state"]
        jobs_cfg = context["jobs_cfg"]

        total_score = 0.0
        for jid, st in jobs_state.items():
            future_batches = self.jobs_orders[jid][st.idx:]
            if batch_id in future_batches:
                # find *all* future positions of this batch
                for k, b in enumerate(future_batches):
                    if b == batch_id:
                        weight = 1.0
                        if self.discount:
                            # simple 1/(1+k) discount to prefer nearer uses
                            weight = 1.0 / (1 + k)
                        if self.objective == "throughput":
                            total_score += jobs_cfg[jid].gen_time * weight
                        elif self.objective == "makespan":
                            lag = max(s.completed for s in jobs_state.values()) - st.completed
                            total_score += jobs_cfg[jid].gen_time * (1 + lag) * weight
                        # extend for fairness etc. if needed
        return total_score

    def choose_evict(self, cache: Cache, t: float, context: dict) -> int:
        # compute future-aware score for each resident
        scores = {bid: self._future_score(bid, context) for bid in cache.resident_ids()}
        min_score = min(scores.values())
        candidates = [bid for bid, sc in scores.items() if sc == min_score]

        if len(candidates) == 1:
            return candidates[0]

        # tie-breaker: Belady's "farthest-in-future"
        farthest_next = -1
        evict_id = candidates[0]
        for bid in candidates:
            next_use = float("inf")
            for jid, st in context["jobs_state"].items():
                future_batches = self.jobs_orders[jid][st.idx:]
                if bid in future_batches:
                    idx = future_batches.index(bid)
                    next_use = min(next_use, idx)
            if next_use > farthest_next:
                farthest_next = next_use
                evict_id = bid
        return evict_id


# NEW: Score-based eviction + proactive prefetch (lookahead)
class ScorePrefetchEvict(ScoreBasedEvict):
    """
    Extends ScoreBasedEvict with ahead-of-time sampling + prefetch:
      - Lookahead K per job
      - Score upcoming (not yet requested) batches
      - Fill free slots; optionally compare-and-replace worst resident
    """
    def __init__(self, objective: str, lookahead: int = 5,
                 alpha: float = 1.0, beta: float = 1.0,
                 replace_if_better: bool = True, replace_margin: float = 0.01):
        super().__init__(objective, alpha=alpha, beta=beta)
        self.name = f"Score+Prefetch-{objective}"
        self.lookahead = lookahead
        self.replace_if_better = replace_if_better
        self.replace_margin = replace_margin

    def _candidate_batches(self, context: dict) -> List[int]:
        jobs_state: Dict[int, JobState] = context["jobs_state"]
        jobs_cfg: Dict[int, JobConfig] = context["jobs_cfg"]
        remaining_jobs: Dict[int, Set[int]] = context["remaining_jobs"]

        candidates = set()
        for jid, st in jobs_state.items():
            order = jobs_cfg[jid].order
            start = st.idx
            end = min(len(order), st.idx + self.lookahead)
            for b in order[start:end]:
                # consider only if some job still needs it
                if len(remaining_jobs.get(b, set())) > 0:
                    candidates.add(b)
        return list(candidates)

    def prefetch(self, cache: Cache, t: float, context: dict):
        if cache.capacity <= 0:
            return
        # gather & score candidates not already resident
        cands = [b for b in self._candidate_batches(context) if b not in cache]
        if not cands:
            return
        scored = sorted(((self._score(b, context), b) for b in cands), reverse=True)

        # 1) Fill any free slots
        while cache.size() < cache.capacity and scored:
            _, b = scored.pop(0)
            if b not in cache:
                cache.insert(b, t)

        # 2) Optional compare-and-replace (avoid thrash with a small margin)
        if self.replace_if_better and scored and cache.size() == cache.capacity:
            best_score, best_b = scored[0]
            resident_scores = [(self._score(bid, context), bid) for bid in cache.resident_ids()]
            min_score, min_bid = min(resident_scores, key=lambda x: x[0])
            if best_score > (1.0 + self.replace_margin) * min_score and best_b not in cache:
                cache.evict(min_bid)
                cache.insert(best_b, t)


# -------------------------- Simulator --------------------------

@dataclass(order=True)
class Event:
    time: float
    job_id: int


class MultiJobSimulator:
    def __init__(self, jobs: List[JobConfig], cache_capacity: int, policy: PolicyBase, seed: int = 0, warm_start=True):
        self.jobs_cfg: Dict[int, JobConfig] = {j.job_id: j for j in jobs}
        self.jobs_state: Dict[int, JobState] = {j.job_id: JobState(job_id=j.job_id) for j in jobs}
        self.cache = Cache(cache_capacity)
        self.policy = policy
        self.time: float = 0.0
        self.event_q: List[Event] = []
        random.seed(seed)
        np.random.seed(seed)

        self.dataset_size = len(jobs[0].order) if jobs else 0
        self.remaining_jobs: Dict[int, Set[int]] = {
            b: set(self.jobs_cfg.keys()) for b in range(self.dataset_size)
        }

        self.total_hits = 0
        self.total_requests = 0
        if warm_start:
            self._warm_cache()
            # NEW: allow policy to prefetch at t=0 after warm start
            self.policy.prefetch(self.cache, t=0.0, context=self._context())

    def _context(self) -> dict:
        return {
            "remaining_jobs": self.remaining_jobs,
            "jobs_state": self.jobs_state,
            "jobs_cfg": self.jobs_cfg,
            "dataset_size": self.dataset_size,
        }
    
    def _warm_cache(self):
        # option 1: first H batches
        for b in range(min(self.cache.capacity, self.dataset_size)):
            self.cache.insert(b, t=0.0)

    def _request_batch(self, job_id: int, t: float):
        cfg = self.jobs_cfg[job_id]
        st = self.jobs_state[job_id]
        if st.idx >= len(cfg.order):
            return

        batch_id = cfg.order[st.idx]
        self.total_requests += 1

        if batch_id in self.cache:
            self.total_hits += 1
            st.hits += 1
            stall = 0.0
            start_compute = t
            finish = start_compute + cfg.compute_time
            st.total_stall += stall
            st.total_compute += cfg.compute_time
            self.cache.touch(batch_id, t)
            item = self.cache.get(batch_id)
            if item:
                item.hit_count += 1
            access_time_for_policy = t
        else:
            stall = cfg.gen_time
            start_compute = t + stall
            finish = start_compute + cfg.compute_time
            st.total_stall += stall
            st.total_compute += cfg.compute_time

            if self.cache.size() >= self.cache.capacity and self.cache.capacity > 0:
                evict_id = self.policy.choose_evict(self.cache, start_compute, self._context())
                self.cache.evict(evict_id)
            if self.cache.capacity > 0:
                self.cache.insert(batch_id, start_compute)

            access_time_for_policy = start_compute

        # notify policy of access (for LRU, etc.)
        self.policy.on_access(self.cache, batch_id, access_time_for_policy)

        # advance progress + remaining_jobs
        st.idx += 1
        st.completed += 1
        st.last_finish_time = finish
        if batch_id in self.remaining_jobs and job_id in self.remaining_jobs[batch_id]:
            self.remaining_jobs[batch_id].remove(job_id)

        # schedule next request
        heapq.heappush(self.event_q, Event(time=finish, job_id=job_id))

        # NEW: let policy prefetch after each request handling
        self.policy.prefetch(self.cache, t=finish, context=self._context())

    def run(self, job_starts: Optional[Dict[int, float]] = None) -> dict:
        for jid in self.jobs_cfg:
            start_time = 0.0 if job_starts is None else job_starts.get(jid, 0.0)
            heapq.heappush(self.event_q, Event(time=start_time, job_id=jid))

        total_batches = self.dataset_size * len(self.jobs_cfg)
        completed_batches = 0

        # initial prefetch opportunity before any requests are processed
        self.policy.prefetch(self.cache, t=0.0, context=self._context())

        while self.event_q:
            ev = heapq.heappop(self.event_q)
            self.time = ev.time
            st = self.jobs_state[ev.job_id]
            if st.completed >= self.dataset_size:
                continue

            self._request_batch(ev.job_id, self.time)
            completed_batches += 1
            if completed_batches >= total_batches:
                break

        # aggregate throughput = sum_j (completed_j / finish_time_j)
        job_throughputs = []
        for st in self.jobs_state.values():
            if st.last_finish_time > 0:
                job_throughputs.append(st.completed / st.last_finish_time)
            else:
                job_throughputs.append(0.0)

        aggregate_throughput = sum(job_throughputs)
        makespan = max(st.last_finish_time for st in self.jobs_state.values())
        throughput = aggregate_throughput
        reuse_rate = self.total_hits / self.total_requests if self.total_requests > 0 else 0.0
        total_stall = sum(st.total_stall for st in self.jobs_state.values())
        total_compute = sum(st.total_compute for st in self.jobs_state.values())
       
        return {
            "policy": self.policy.name,
            "makespan": makespan,
            "throughput": throughput,
            "reuse_rate": reuse_rate,
            "total_stall": total_stall,
            "total_compute": total_compute,
            "hits": self.total_hits,
            "requests": self.total_requests,
            "jobs": {jid: vars(st) for jid, st in self.jobs_state.items()},
        }


# -------------------------- Workload Generator --------------------------

def make_workload(num_jobs=4, dataset_size=200, seed=0,
                  compute_times=(0.4, 0.6, 0.8, 1),
                  gen_times=(0.5, 0.5, 0.5, 0.5)) -> List[JobConfig]:
    random.seed(seed)
    np.random.seed(seed)
    jobs = []
    for j in range(num_jobs):
        order = list(range(dataset_size))
        # random.shuffle(order)  # optional: keep identical order for ML realism
        ct = compute_times[j % len(compute_times)]
        gt = gen_times[j % len(gen_times)]
        jobs.append(JobConfig(job_id=j, compute_time=ct, gen_time=gt, order=order))
    return jobs


def run_experiment(cache_capacity=15, dataset_size=8000, num_jobs=4, seed=7):
    jobs = make_workload(
        num_jobs=num_jobs,
        dataset_size=dataset_size,
        seed=seed,
        compute_times=(0.5, 1.0, 2.0, 4.0),
        gen_times=(5, 5, 5, 5)
    )

    policies = [
        LRUEvict(),
        ScoreBasedEvict("throughput"),
        ScorePrefetchEvict("throughput", lookahead=8, replace_if_better=True, replace_margin=0.05),  # NEW
        ScoreOracleEvict(
            jobs_cfg=jobs,
            jobs_orders={jid: job.order for jid, job in enumerate(jobs)},
            objective="throughput")
    ]

    results = []
    for pol in policies:
        sim = MultiJobSimulator(jobs=jobs, cache_capacity=cache_capacity, policy=pol, seed=seed, warm_start=False)
        # Example staggered starts (uncomment to stress misalignment):
        # job_starts = {0: 0.0, 1: 50.0, 2: 100.0, 3: 150.0}
        out = sim.run()  # or sim.run(job_starts=job_starts)
        results.append(out)

    df = pd.DataFrame([
        {
            "Policy": r["policy"],
            "Makespan": r["makespan"],
            "Throughput": r["throughput"],
            "ReuseRate": r["reuse_rate"],
            "TotalStall": r["total_stall"],
            "TotalCompute": r["total_compute"],
            "Hits": r["hits"],
            "Requests": r["requests"],
        }
        for r in results
    ]).sort_values(by="Throughput", ascending=False)

    return df, results


if __name__ == "__main__":
    df, results = run_experiment(cache_capacity=100, dataset_size=500, num_jobs=4, seed=42)
    for result in results:
        print(f"Policy: {result['policy']}, Throughput: {result['throughput']:.2f}, ReuseRate: {result['reuse_rate']:.2f}")
