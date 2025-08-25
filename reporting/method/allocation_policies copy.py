import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# -----------------------------
# Paper-style settings
# -----------------------------
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine"],
    "axes.labelsize": 14,
    "font.size": 14,
    "legend.fontsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.linewidth": 2,
    "lines.markersize": 7
})
MARKERS = {
    "Uniform": "o",
    "Balanced (τ=0)": "D",
    "Balanced (τ=0.25)": "x",
    "Balanced (τ=0.5)": "s",
    "Balanced (τ=0.75)": "D",
    "Balanced (τ=0.95)": "^",
    "Balanced (τ=1)": "v",
    "Thput-opt": "s",
    "DP-opt": "D",
    "Makespan-opt": "D"
}
LINESTYLES = {k: "-" for k in MARKERS}
COLORS = {
    "Uniform": "#50762a",
    "Balanced (τ=0)": "#e31a1c",
    "Balanced (τ=0.25)": "#ff7f00",
    "Balanced (τ=0.5)": "#6a3d9a",
    "Balanced (τ=0.75)": "#e9c913",
    "Balanced (τ=0.95)": "#e9c913",
    "Balanced (τ=1)": "#1f78b4",
    "Thput-opt": "#0a0d0f",
    "DP-opt": "#b2df8a",
    "Makespan-opt": "#fb9a99"
}

# -----------------------------
# Job setup
# -----------------------------
num_batches = 100
jobs = [
    {"name": "Job A", "c": 1.0, "s": 2.0,  "B": num_batches},  # very data-bound
    {"name": "Job B", "c": 1.0, "s": 1.0,  "B": num_batches},  # moderately data-bound
    {"name": "Job C", "c": 1.0, "s": 0.3,  "B": num_batches},  # lighter stalls
    {"name": "Job D", "c": 1.0, "s": 0.05, "B": num_batches},  # nearly compute-bound
]


TOTAL_BATCHES = sum(j["B"] for j in jobs)

# -----------------------------
# Runtime + metrics
# -----------------------------
def compute_runtimes(jobs, allocation):
    runtimes = {}
    for job in jobs:
        name, c, s, B = job["name"], job["c"], job["s"], job["B"]
        h = min(allocation.get(name, 0), B)
        misses = B - h
        runtimes[name] = h*c + misses*(c+s)
    return runtimes

def makespan(jobs, allocation):
    return max(compute_runtimes(jobs, allocation).values())

def aggregate_throughput(jobs, allocation):
    runtimes = compute_runtimes(jobs, allocation)
    return sum(job["B"]/runtimes[job["name"]] for job in jobs)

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
def greedy_allocation(jobs, H):
    """
    Marginal-gain greedy allocation.
    Iteratively assign hits to the job that gives the largest increase in aggregate throughput.
    """
    # init hits
    hits = {j["name"]: 0 for j in jobs}
    
    def marginal_gain(job, h):
        """Return marginal throughput gain if this job gets one more hit."""
        c, s, B = job["c"], job["s"], job["B"]
        if h >= B:
            return 0.0
        T_curr = c + (1 - h / B) * s
        T_new  = c + (1 - (h + 1) / B) * s
        return (1 / T_new) - (1 / T_curr)

    # assign hits one by one
    for _ in range(H):
        best_gain, chosen = -1, None
        for j in jobs:
            name = j["name"]
            gain = marginal_gain(j, hits[name])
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
                continue
            C[name] = B*c + (B-h)*s
        if not C:
            break
        maxC = max(C.values())
        candidates = [j for j in jobs if C.get(j["name"], -1) == maxC]
        chosen = max(candidates, key=lambda j: j["s"])["name"]
        hits[chosen] += 1
    return hits


def dp_allocation(jobs, H):
    """
    Dynamic programming allocation that maximizes aggregate throughput.
    jobs: list of dicts with keys {"name", "c", "s", "B"}
    H: total number of hits to allocate
    Returns: dict mapping job name -> hits
    """
    N = len(jobs)
    # dp[i][h] = max throughput considering first i jobs with h hits
    dp = [[0.0] * (H + 1) for _ in range(N + 1)]
    choice = [[0] * (H + 1) for _ in range(N + 1)]

    def job_throughput(job, h):
        c, s, B = job["c"], job["s"], job["B"]
        h = min(h, B)
        return job["B"] / (h * c + (job["B"] - h) * (c + s))

    # fill table
    for i in range(1, N + 1):
        job = jobs[i - 1]
        for h in range(H + 1):
            best_val, best_k = -1, 0
            for k in range(min(job["B"], h) + 1):  # allocate k hits to job i
                val = dp[i - 1][h - k] + job_throughput(job, k)
                if val > best_val:
                    best_val, best_k = val, k
            dp[i][h] = best_val
            choice[i][h] = best_k

    # backtrack allocations
    hits = {}
    h = H
    for i in range(N, 0, -1):
        k = choice[i][h]
        hits[jobs[i - 1]["name"]] = k
        h -= k

    return hits


def hybrid_allocation(jobs, H, tau=0.5):
    """
    Hybrid policy with proper normalization.
    tau=0 -> makespan-opt
    tau=1 -> throughput-opt
    """
    hits = {j["name"]: 0 for j in jobs}
    for _ in range(H):
        runtimes = compute_runtimes(jobs, hits)
        straggler = max(runtimes, key=runtimes.get)

        dthetas, bonuses = {}, {}
        for j in jobs:
            name, c, s, B = j["name"], j["c"], j["s"], j["B"]
            if hits[name] >= B:
                continue
            T_current = c + (1 - hits[name]/B) * s
            T_new     = c + (1 - (hits[name]+1)/B) * s
            dthetas[name] = max(1/T_new - 1/T_current, 0.0)
            bonuses[name] = s if name == straggler else 0.0

        if not dthetas:
            break

        max_dtheta = max(dthetas.values())
        max_bonus  = max(bonuses.values())

        best_score, chosen = -1, None
        for name in dthetas:
            d_norm = dthetas[name] / max_dtheta if max_dtheta > 0 else 0.0
            b_norm = bonuses[name] / max_bonus if max_bonus > 0 else 0.0
            score  = tau * d_norm + (1 - tau) * b_norm
            if score > best_score:
                best_score, chosen = score, name

        hits[chosen] += 1

    return hits



# -----------------------------
# Run experiment
# -----------------------------
taus = []
strategies = {
        "Uniform": uniform_allocation,
        "Makespan-opt": makespan_allocation,
        "Thput-opt": greedy_allocation,
        "DP-opt": dp_allocation,
}
for tau in taus:
    strategies[f"Balanced (τ={tau})"] = lambda jobs, H, tau=tau: hybrid_allocation(jobs, H, tau)

cache_percents = np.linspace(0, 100, 11)
results_makespan = {name: [] for name in strategies}
results_throughput = {name: [] for name in strategies}

for pct in cache_percents:
    H = int(pct / 100 * TOTAL_BATCHES)
    for name, alloc_fn in strategies.items():
        allocation = alloc_fn(jobs, H)
        ms = makespan(jobs, allocation)
        agg_tp = aggregate_throughput(jobs, allocation)
        results_makespan[name].append(ms)
        results_throughput[name].append(agg_tp)

# -----------------------------
# Plotting
# -----------------------------
fig, ax = plt.subplots(figsize=(10, 6))
for name, ms in results_makespan.items():
    ax.plot(cache_percents, ms, LINESTYLES[name],
            marker=MARKERS[name], color=COLORS[name], label=name)
ax.set_xlabel("Cache Budget (%)")
ax.set_ylabel("Makespan (s)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="upper right", fontsize=12, frameon=True, framealpha=0.7)
plt.tight_layout(pad=0.2)
plt.savefig("cache_allocation_experiment_a.pdf", bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(10, 6))
for name, tp in results_throughput.items():
    ax.plot(cache_percents, tp, LINESTYLES[name],
            marker=MARKERS[name], color=COLORS[name], label=name)
ax.set_xlabel("Cache Budget (%)")
ax.set_ylabel("Agg. Throughput (batches/s)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="lower right", fontsize=12, frameon=True, framealpha=0.7)
plt.tight_layout(pad=0.2)
plt.savefig("cache_allocation_experiment_b.pdf", bbox_inches="tight")
plt.show()
