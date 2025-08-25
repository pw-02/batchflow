import matplotlib.pyplot as plt
import numpy as np

# -----------------------
# Job setup
# -----------------------
num_batches = 100
jobs = [
    {"name": "Job A", "c": 1.0, "s": 2.0,  "B": num_batches},  # very data-bound
    {"name": "Job B", "c": 1.0, "s": 1.0,  "B": num_batches},  # moderately data-bound
    {"name": "Job C", "c": 1.0, "s": 0.3,  "B": num_batches},  # lighter stalls
    {"name": "Job D", "c": 1.0, "s": 0.05, "B": num_batches},  # nearly compute-bound
]

def throughput(job, h):
    """Throughput of one job with h hits."""
    c, s, B = job["c"], job["s"], job["B"]
    return 1.0 / (c + (1 - h/B) * s)

def agg_throughput(jobs, hits):
    return sum(throughput(j, hits[j["name"]]) for j in jobs)

# -----------------------
# 1. Naive allocation
# -----------------------
def naive_allocation(jobs, H):
    hits = {j["name"]: 0 for j in jobs}
    sorted_jobs = sorted(jobs, key=lambda j: j["s"], reverse=True)
    remaining = H
    for j in sorted_jobs:
        alloc = min(j["B"], remaining)
        hits[j["name"]] += alloc
        remaining -= alloc
        if remaining <= 0:
            break
    return hits

# -----------------------
# 2. Greedy marginal allocation
# -----------------------
def marginal_allocation(jobs, H):
    hits = {j["name"]: 0 for j in jobs}
    for _ in range(H):
        best_gain, chosen = -1, None
        current = agg_throughput(jobs, hits)
        for j in jobs:
            if hits[j["name"]] < j["B"]:
                trial = hits.copy()
                trial[j["name"]] += 1
                gain = agg_throughput(jobs, trial) - current
                if gain > best_gain:
                    best_gain, chosen = gain, j["name"]
        if chosen:
            hits[chosen] += 1
    return hits

# -----------------------
# 3. DP-optimal allocation
# -----------------------
def dp_allocation(jobs, H):
    N = len(jobs)
    dp = [[0.0]*(H+1) for _ in range(N+1)]
    choice = [[0]*(H+1) for _ in range(N+1)]

    for i in range(1, N+1):
        job = jobs[i-1]
        for h in range(H+1):
            best_val, best_k = -1, 0
            for k in range(min(job["B"], h)+1):
                val = dp[i-1][h-k] + throughput(job, k)
                if val > best_val:
                    best_val, best_k = val, k
            dp[i][h] = best_val
            choice[i][h] = best_k

    # backtrack
    hits = {}
    h = H
    for i in range(N, 0, -1):
        k = choice[i][h]
        hits[jobs[i-1]["name"]] = k
        h -= k

    return hits

# -----------------------
# Run experiment
# -----------------------
H_values = np.arange(0, 301, 10)
throughput_naive = []
throughput_marg = []
throughput_dp = []

for H in H_values:
    h_naive = naive_allocation(jobs, H)
    h_marg = marginal_allocation(jobs, H)
    h_dp = dp_allocation(jobs, H)

    throughput_naive.append(agg_throughput(jobs, h_naive))
    throughput_marg.append(agg_throughput(jobs, h_marg))
    throughput_dp.append(agg_throughput(jobs, h_dp))

    # Print a few checkpoints
    if H % 100 == 0:
        print(f"H={H}")
        print("  Naive:", h_naive, "Agg =", throughput_naive[-1])
        print("  Marg :", h_marg,  "Agg =", throughput_marg[-1])
        print("  DP   :", h_dp,    "Agg =", throughput_dp[-1])

# -----------------------
# Plot results
# -----------------------
plt.figure(figsize=(6,4))
plt.plot(H_values, throughput_naive, "--", label="Naive")
plt.plot(H_values, throughput_marg, "-", label="Greedy (marginal)")
plt.plot(H_values, throughput_dp, ":", label="DP-optimal", linewidth=2)
plt.xlabel("Cache hit budget (H)")
plt.ylabel("Aggregate throughput (batches/sec)")
plt.title("Naive vs Greedy vs DP Allocation")
plt.legend()
plt.grid(True, linestyle=":")
plt.tight_layout()
plt.show()
