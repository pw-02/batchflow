import matplotlib.pyplot as plt
import numpy as np
import matplotlib
import matplotlib.patches as mpatches

# -----------------------------
# Paper-style settings
# -----------------------------
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine"],
    "axes.labelsize": 10,
    "font.size": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 1.2,
})

COLORS = {
    "Uniform": "#50762a",
    "Throughput-Optimized": "#1f78b4",
    "Makespan-Optimized": "#e31a1c"
}

HATCHES = {
    "Uniform": "//",
    "Throughput-Optimized": "\\\\",
    "Makespan-Optimized": "xx",
}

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
    "Throughput-Optimized": throughput_allocation,
    "Makespan-Optimized": makespan_allocation,
}

cache_percents = np.linspace(0, 100, 11)
cache_percents = [20,40,60,80]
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
# Normalize vs baseline (0% cache)
# -----------------------------
baseline_ms = {name: results_makespan[name][0] for name in strategies}
baseline_tp = {name: results_throughput[name][0] for name in strategies}

speedup_makespan = {
    name: [baseline_ms[name] / v if v > 0 else 0 for v in vals]
    for name, vals in results_makespan.items()
}
improvement_tp = {
    name: [v / baseline_tp[name] if baseline_tp[name] > 0 else 0 for v in vals]
    for name, vals in results_throughput.items()
}

# -----------------------------
# Plotting normalized results
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.2))  # single-column width

bar_width = 0.25
x = np.arange(len(cache_percents))

# Panel (a): Makespan Speedup
ax = axes[0]
for i, (name, vals) in enumerate(speedup_makespan.items()):
    ax.bar(x + i*bar_width, vals,
           width=bar_width,
           label=name,
           color=COLORS[name],
           hatch=HATCHES[name],
           edgecolor="black",
           linewidth=0.7)
    # annotate every other bar
    for j, v in enumerate(vals):
        if j % 2 == 0:
            ax.text(x[j] + i*bar_width, v + 0.05, f"{v:.2f}×",
                    ha="center", va="bottom", fontsize=7)

ax.set_xticks(x + bar_width)
ax.set_xticklabels([f"{int(p)}%" for p in cache_percents])
ax.set_xlabel("Cache Budget (%)")
ax.set_ylabel("Makespan Speedup (×)")
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.text(-0.6, max(max(vals) for vals in speedup_makespan.values()) + 0.3,
        "(a)", fontsize=10, weight="bold")

# Panel (b): Throughput Gain
ax = axes[1]
for i, (name, vals) in enumerate(improvement_tp.items()):
    ax.bar(x + i*bar_width, vals,
           width=bar_width,
           label=name,
           color=COLORS[name],
           hatch=HATCHES[name],
           edgecolor="black",
           linewidth=0.7)
    for j, v in enumerate(vals):
        if j % 2 == 0:
            ax.text(x[j] + i*bar_width, v + 0.05, f"{v:.2f}×",
                    ha="center", va="bottom", fontsize=7)

ax.set_xticks(x + bar_width)
ax.set_xticklabels([f"{int(p)}%" for p in cache_percents])
ax.set_xlabel("Cache Budget (%)")
ax.set_ylabel("Throughput Gain (×)")
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.text(-0.6, max(max(vals) for vals in improvement_tp.values()) + 0.3,
        "(b)", fontsize=10, weight="bold")

# Shared legend
handles = [mpatches.Patch(facecolor=COLORS[name],
                          hatch=HATCHES[name],
                          edgecolor="black",
                          label=name)
           for name in strategies]
fig.legend(handles,
           [h.get_label() for h in handles],
           loc="upper center",
           bbox_to_anchor=(0.5, 1.22),
           ncol=len(strategies),
           fontsize=9,
           frameon=False)

plt.tight_layout(pad=0.2, w_pad=0.6)
plt.savefig("cache_allocation_experiment_speedup.pdf", bbox_inches="tight")
plt.show()
