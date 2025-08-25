import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
n_jobs = 4
alphas = np.array([0.6, 0.4, 0.2, 0.1])  # data-bound fractions for each job
B_grid = np.linspace(0, 1.0, 101)        # total cache hit budget (0–100%)

# -----------------------------
# Helper functions
# -----------------------------
def throughput(alphas, h):
    """Aggregate throughput given allocation h (fraction of hits per job)."""
    tau = 1.0 - alphas * h
    tau = np.clip(tau, 1e-6, None)  # avoid divide-by-zero
    return (1.0 / tau).sum()

def even_allocation(B, n):
    """Even allocation of budget B across n jobs."""
    return np.full(n, B / n)

def throughput_oriented_allocation(B, alphas, steps=1000):
    """Greedy water-filling allocation of budget B to maximize throughput."""
    n = len(alphas)
    h = np.zeros(n)
    delta = B / steps
    for _ in range(steps):
        marg = (alphas) / (1 - alphas * h)**2
        marg[h >= 1.0] = -np.inf
        k = np.argmax(marg)
        if not np.isfinite(marg[k]):
            break
        incr = min(delta, 1.0 - h[k])
        h[k] += incr
    return h

# -----------------------------
# Compute throughputs
# -----------------------------
T_even = []
T_tp = []
baseline = throughput(alphas, np.zeros_like(alphas))  # no-cache baseline

for B in B_grid:
    if np.isclose(B, 1.0):  # force 100% hits at full budget
        h_even = np.ones_like(alphas)
        h_tp = np.ones_like(alphas)
    else:
        h_even = even_allocation(B, n_jobs)
        h_tp = throughput_oriented_allocation(B, alphas, steps=5000)
    T_even.append(throughput(alphas, h_even) / baseline)
    T_tp.append(throughput(alphas, h_tp) / baseline)

T_even = np.array(T_even)
T_tp = np.array(T_tp)

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(5.0, 3.5))
plt.plot(B_grid * 100, T_even, label="Even allocation (reuse-maximizing)", linewidth=2)
plt.plot(B_grid * 100, T_tp, label="Throughput-oriented allocation", linewidth=2)
plt.xlabel("Cache hit budget (%)")
plt.ylabel("Normalized aggregate throughput")
plt.title("Throughput vs. Cache-Hit Budget (4 jobs)")
plt.legend()
plt.grid(True, linewidth=0.5, alpha=0.6)
plt.tight_layout()
plt.savefig("throughput_vs_budget_4jobs_fixed.pdf", bbox_inches="tight")
plt.show()
