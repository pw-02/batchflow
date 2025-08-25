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

MARKERS = {"Uniform": "o", "Thput-opt": "s", "Mkspan-opt": "D", "Hybrid (τ=0.5)": "x"}
LINESTYLES = {"Uniform": "-", "Thput-opt": "--", "Mkspan-opt": "-.", "Hybrid (τ=0.5)": "-."}
COLORS = {"Uniform": "#50762a", "Thput-opt": "#1f78b4", "Mkspan-opt": "#e31a1c", "Hybrid (τ=0.5)": "#ff7f00"}

# -----------------------------
# Job setup
# -----------------------------
num_batches = 100
jobs = [
    {"name": "Job A", "c": 1.0, "s": 0.8, "B": num_batches},  # highly data-bound
    {"name": "Job B", "c": 1.0, "s": 0.5, "B": num_batches},  # moderate
    {"name": "Job C", "c": 1.0, "s": 0.2, "B": num_batches},  # lighter stalls
    {"name": "Job D", "c": 1.0, "s": 0.1, "B": num_batches},  # compute-bound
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
            if hits[name] >= B:
                continue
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
                continue
            C[name] = B*c + (B-h)*s
        if not C:
            break
        maxC = max(C.values())
        candidates = [j for j in jobs if C.get(j["name"], -1) == maxC]
        chosen = max(candidates, key=lambda j: j["s"])["name"]
        hits[chosen] += 1
    return hits

# -----------------------------
# Hybrid allocation (Option B: weighted blend)
# -----------------------------
def hybrid_allocation(jobs, H, tau=0.5):
    """
    Hybrid policy controlled by tau in [0,1].
    tau=0 -> makespan-opt
    tau=1 -> throughput-opt
    """
    hits = {j["name"]: 0 for j in jobs}
    for _ in range(H):
        best_score, chosen = -1, None
        # compute current makespan
        runtimes = compute_runtimes(jobs, hits)
        straggler = max(runtimes, key=runtimes.get)
        for j in jobs:
            name, c, s, B = j["name"], j["c"], j["s"], j["B"]
            if hits[name] >= B:
                continue
            # marginal throughput gain
            T_current = c + (1 - hits[name]/B) * s
            T_new = c + (1 - (hits[name]+1)/B) * s
            dtheta = 1/T_new - 1/T_current
            # straggler bonus
            straggler_bonus = (1 if name == straggler else 0) * s
            score = tau * dtheta + (1 - tau) * straggler_bonus
            if score > best_score:
                best_score, chosen = score, name
        if chosen is None:
            break
        hits[chosen] += 1
    return hits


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
# Run experiment
# -----------------------------
strategies = {
    "Uniform": uniform_allocation,
    "Thput-opt": lambda jobs, H: hybrid_allocation(jobs, H, tau=1.0),
    "Mkspan-opt": lambda jobs, H: hybrid_allocation(jobs, H, tau=0),
    # "Hybrid (τ=0.5)": lambda jobs, H: hybrid_allocation(jobs, H, tau=0.5),

}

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
# Normalization options
# -----------------------------
NORMALIZE = None   # options: None, "baseline", "optimal"

if NORMALIZE:
    # baseline = 0% cache
    baseline_ms = {name: results_makespan[name][0] for name in strategies}
    baseline_tp = {name: results_throughput[name][0] for name in strategies}
    # optimal = 100% cache
    optimal_ms = {name: results_makespan[name][-1] for name in strategies}
    optimal_tp = {name: results_throughput[name][-1] for name in strategies}

    for name in strategies:
        if NORMALIZE == "baseline":
            results_makespan[name] = [ms / baseline_ms[name] for ms in results_makespan[name]]
            results_throughput[name] = [tp / baseline_tp[name] for tp in results_throughput[name]]
        elif NORMALIZE == "optimal":
            results_makespan[name] = [ms / optimal_ms[name] for ms in results_makespan[name]]
            results_throughput[name] = [tp / optimal_tp[name] for tp in results_throughput[name]]
# -----------------------------
# Plotting - separate figures
# -----------------------------

# === (a) Makespan ===
fig, ax = plt.subplots(figsize=(3.7, 2.9))  # single-column width
for name, ms in results_makespan.items():
    ax.plot(cache_percents, ms,
            LINESTYLES[name], marker=MARKERS[name],
            color=COLORS[name], label=name)
ax.set_xlabel("Cache Budget (%)")
ax.set_ylabel("Makespan" + (" (normalized)" if NORMALIZE else " (s)"))
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="upper right", fontsize=12,  frameon=True, framealpha=0.7)
# shared legend
handles, labels = ax.get_legend_handles_labels()
# fig.legend(handles, labels,
#            loc="upper center",
#            bbox_to_anchor=(0.5, 1.15),
#            ncol=len(labels),
#            fontsize=9,
#            frameon=False)

plt.tight_layout(pad=0.2)
plt.savefig("cache_allocation_experiment_a.pdf", bbox_inches="tight")
plt.show()
plt.close(fig)

# === (b) Throughput ===
fig, ax = plt.subplots(figsize=(3.7, 2.9))  # single-column width
for name, tp in results_throughput.items():
    ax.plot(cache_percents, tp,
            LINESTYLES[name], marker=MARKERS[name],
            color=COLORS[name], label=name)
ax.set_xlabel("Cache Budget (%)")
ax.set_ylabel("Agg. Tput" + (" (normalized)" if NORMALIZE else " (batches/s)"))
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="lower right", fontsize=12, frameon=True, framealpha=0.7)
# shared legend again (optional)
handles, labels = ax.get_legend_handles_labels()
# fig.legend(handles, labels,
#            loc="upper center",
#            bbox_to_anchor=(0.5, 1.15),
#            ncol=len(labels),
#            fontsize=9,
#            frameon=False)

plt.tight_layout(pad=0.2)
plt.savefig("cache_allocation_experiment_b.pdf", bbox_inches="tight")
plt.show()
plt.close(fig)