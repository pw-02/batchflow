import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Job setup (4 jobs)
# -----------------------------
jobs = [
    {"name": "Job A", "c": 1.0, "s": 0.1, "B": 100},
    {"name": "Job B", "c": 1.0, "s": 0.6, "B": 100},
    {"name": "Job C", "c": 1.0, "s": 0.2, "B": 100},
    {"name": "Job D", "c": 1.0, "s": 0.1, "B": 100},
]
TOTAL_BATCHES = sum(j["B"] for j in jobs)

# -----------------------------
# Allocation strategies
# -----------------------------
def greedy_allocation(jobs, H):
    sorted_jobs = sorted(jobs, key=lambda j: j["s"], reverse=True)
    hits, remaining = {}, H
    for job in sorted_jobs:
        assign = min(job["B"], remaining)
        hits[job["name"]] = assign
        remaining -= assign
    return hits

def marginal_greedy_allocation(jobs, H):
    hits = {j["name"]: 0 for j in jobs}
    for _ in range(H):
        best_job, best_gain = None, -1
        for j in jobs:
            name, c, s, B = j["name"], j["c"], j["s"], j["B"]
            if hits[name] < B:
                h = hits[name] / B
                gain = s / (c + s * (1 - h))**2
                if gain > best_gain:
                    best_job, best_gain = name, gain
        if best_job:
            hits[best_job] += 1
    return hits

def proportional_allocation(jobs, H):
    total_stall = sum(j["s"] for j in jobs)
    hits = {j["name"]: 0 for j in jobs}
    raw_alloc = {j["name"]: H * j["s"] / total_stall for j in jobs}

    allocated = 0
    for j in jobs:
        name = j["name"]
        assign = min(int(raw_alloc[name]), j["B"])
        hits[name] = assign
        allocated += assign

    remaining = H - allocated
    remainders = sorted(
        jobs, key=lambda j: (raw_alloc[j["name"]] - hits[j["name"]]), reverse=True
    )
    for j in remainders:
        name = j["name"]
        while remaining > 0 and hits[name] < j["B"]:
            hits[name] += 1
            remaining -= 1

    return hits

def even_allocation(jobs, H):
    n = len(jobs)
    base, remainder = H // n, H % n
    hits = {}
    for i, job in enumerate(jobs):
        hits[job["name"]] = min(job["B"], base + (1 if i < remainder else 0))
    return hits

def hybrid_allocation(jobs, H):
    hits = {j["name"]: 0 for j in jobs}
    runtimes = {j["name"]: j["B"] * (j["c"] + j["s"]) for j in jobs}
    for _ in range(H):
        max_runtime = max(runtimes.values())
        scores = {}
        for j in jobs:
            name = j["name"]
            if hits[name] < j["B"]:
                scores[name] = j["s"] * (runtimes[name] / max_runtime)
            else:
                scores[name] = -1
        chosen = max(scores, key=scores.get)
        hits[chosen] += 1
        runtimes[chosen] -= jobs[[jj["name"] for jj in jobs].index(chosen)]["s"]
    return hits

# -----------------------------
# Runtime + makespan computation
# -----------------------------
def compute_runtimes(jobs, allocation):
    runtimes = {}
    for job in jobs:
        name, c, s, B = job["name"], job["c"], job["s"], job["B"]
        hits = allocation.get(name, 0)
        misses = B - hits
        runtimes[name] = hits * c + misses * (c + s)
    return runtimes

def makespan(jobs, allocation):
    return max(compute_runtimes(jobs, allocation).values())

def total_runtime(jobs, allocation):
    return sum(compute_runtimes(jobs, allocation).values())

# -----------------------------
# Run experiment
# -----------------------------
strategies = {
    "Greedy": greedy_allocation,
    # "Marginal Greedy": marginal_greedy_allocation,
    "Proportional": proportional_allocation,
    "Even": even_allocation,
    "Hybrid": hybrid_allocation,
}

cache_percents = np.linspace(0, 100, 11)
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

        # Print allocations + times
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
