import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Job setup
# -----------------------------
jobs = [
    {"name": "Job A", "c": 1.0, "s": 0.8, "B": 100},   # highly data-bound
    {"name": "Job B", "c": 1.0, "s": 0.5, "B": 100},   # moderate
    {"name": "Job C", "c": 1.0, "s": 0.2, "B": 100},   # lighter stalls
    {"name": "Job D", "c": 1.0, "s": 0.1, "B": 100},   # almost compute-bound
]
TOTAL_BATCHES = sum(j["B"] for j in jobs)

# -----------------------------
# Allocation policies
# -----------------------------

def uniform_allocation(jobs, H):
    n = len(jobs)
    base, remainder = divmod(H, n)
    hits = {}
    for i, job in enumerate(jobs):
        assign = base + (1 if i < remainder else 0)
        hits[job["name"]] = min(job["B"], assign)
    return hits

def throughput_allocation(jobs, H):
    hits = {j["name"]: 0 for j in jobs}
    for _ in range(H):
        best_gain, chosen = -1, None
        for j in jobs:
            name, c, s, B = j["name"], j["c"], j["s"], j["B"]
            if hits[name] >= B:   # already fully cached
                continue
            # throughput gain = stall saved / new per-batch time
            T_current = c + (1 - hits[name]/B) * s
            T_new = c + (1 - (hits[name]+1)/B) * s
            gain = 1/T_new - 1/T_current
            if gain > best_gain:
                best_gain, chosen = gain, name
        if chosen is None:
            break
        hits[chosen] += 1
    return hits

def makespan_allocation(jobs, H):
    hits = {j["name"]: 0 for j in jobs}
    for _ in range(H):
        C = {}
        for j in jobs:
            name, c, s, B = j["name"], j["c"], j["s"], j["B"]
            h = hits[name]
            if h >= B:
                continue  # cannot assign more than B
            C[name] = B*c + (B-h)*s
        if not C:  # all jobs saturated
            break
        maxC = max(C.values())
        candidates = [j for j in jobs if C.get(j["name"], -1) == maxC]
        chosen = max(candidates, key=lambda j: j["s"])["name"]
        hits[chosen] += 1
    return hits

# -----------------------------
# Runtime + makespan computation
# -----------------------------
def compute_runtimes(jobs, allocation):
    runtimes = {}
    for job in jobs:
        name, c, s, B = job["name"], job["c"], job["s"], job["B"]
        h = allocation.get(name, 0)
        h = min(h, B)  # clamp
        misses = B - h
        runtimes[name] = h*c + misses*(c+s)
    return runtimes

def makespan(jobs, allocation):
    return max(compute_runtimes(jobs, allocation).values())

def total_runtime(jobs, allocation):
    return sum(compute_runtimes(jobs, allocation).values())

# -----------------------------
# Run experiment
# -----------------------------
strategies = {
    "Uniform": uniform_allocation,
    "Throughput-Optimized": throughput_allocation,
    "Makespan-Optimized": makespan_allocation,
}

cache_percents = np.linspace(0, 100, 11)  # 0%–100% cache budget
results_makespan = {name: [] for name in strategies}
results_total = {name: [] for name in strategies}

for pct in cache_percents:
    H = int(pct / 100 * TOTAL_BATCHES)
    for name, alloc_fn in strategies.items():
        allocation = alloc_fn(jobs, H)
        ms = makespan(jobs, allocation)
        tot = total_runtime(jobs, allocation)

        results_makespan[name].append(ms)
        results_total[name].append(tot)

        print(f"{name} @ {pct:.0f}% cache ({H} hits):")
        print(f"  Allocation: {allocation}")
        print(f"  Makespan: {ms:.1f}s")
        print(f"  Total runtime: {tot:.1f}s\n")

# -----------------------------
# Plots
# -----------------------------
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
for name, ms in results_makespan.items():
    plt.plot(cache_percents, ms, "-o", label=name)
plt.xlabel("Cache Budget (% of Total Batches)")
plt.ylabel("Makespan (s)")
plt.title("Makespan vs Cache Budget")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

plt.subplot(1,2,2)
for name, tot in results_total.items():
    plt.plot(cache_percents, tot, "-o", label=name)
plt.xlabel("Cache Budget (% of Total Batches)")
plt.ylabel("Total Runtime (s)")
plt.title("Aggregate Runtime vs Cache Budget")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.show()
