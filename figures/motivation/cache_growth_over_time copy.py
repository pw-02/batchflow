import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from collections import OrderedDict


def thousands_formatter(x, pos):
    if x >= 1000:
        return f"{x/1000:.0f}K"
    return f"{x:.0f}"


class LRUCache:
    def __init__(self, capacity_batches: int):
        self.capacity = capacity_batches
        self.data = OrderedDict()
        self.evictions = 0

    def contains(self, key: int) -> bool:
        if key not in self.data:
            return False
        self.data.move_to_end(key)
        return True

    def insert(self, key: int) -> None:
        if key in self.data:
            self.data.move_to_end(key)
            return
        self.data[key] = True
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
            self.evictions += 1

    def __len__(self):
        return len(self.data)


def positive_normal(rng, mean, rel_std, minimum=1e-6):
    """
    Draw from a normal distribution with relative stddev, clipped to minimum.
    """
    if mean <= 0:
        return 0.0
    std = rel_std * mean
    return max(rng.normal(mean, std), minimum)


def simulate_two_jobs(
    t_comp_fast: float,
    t_comp_slow: float,
    prep_time: float,
    duration_s: float,
    cache_capacity_batches: int,
    compute_jitter: float = 0.05,
    prep_jitter: float = 0.10,
    seed: int | None = None,
):
    """
    Two jobs consume the same ordered batch IDs: 0,1,2,...

    Modeling assumptions:
    - A cache miss requires preprocessing.
    - A cache hit avoids preprocessing.
    - Preprocessing and GPU compute overlap, so miss service time is:
          max(preprocessing time, compute time)
      instead of preprocessing + compute.
    - A hit service time is just compute time.
    - Prepared batches are reusable across jobs if they remain in cache.
    - Finite cache uses LRU eviction.
    - Small jitter is added to avoid unrealistic lockstep behavior.
    """

    rng = np.random.default_rng(seed)
    cache = LRUCache(cache_capacity_batches)

    # next time each job is ready to request/process its next batch
    t_fast = 0.0
    t_slow = 0.0

    # next batch id each job needs
    next_batch_fast = 0
    next_batch_slow = 0

    # counters
    done_fast = 0
    done_slow = 0
    hits_fast = 0
    hits_slow = 0
    misses_fast = 0
    misses_slow = 0

    peak_gap_batches = 0
    gap_trace = []

    while True:
        current_t = min(t_fast, t_slow)
        if current_t > duration_s:
            break

        if t_fast <= t_slow:
            batch_id = next_batch_fast
            comp = positive_normal(rng, t_comp_fast, compute_jitter)

            if cache.contains(batch_id):
                hits_fast += 1
                service_time = comp
            else:
                misses_fast += 1
                prep = positive_normal(rng, prep_time, prep_jitter) if prep_time > 0 else 0.0
                service_time = max(prep, comp)
                cache.insert(batch_id)

            t_fast += service_time
            next_batch_fast += 1
            done_fast += 1

        else:
            batch_id = next_batch_slow
            comp = positive_normal(rng, t_comp_slow, compute_jitter)

            if cache.contains(batch_id):
                hits_slow += 1
                service_time = comp
            else:
                misses_slow += 1
                prep = positive_normal(rng, prep_time, prep_jitter) if prep_time > 0 else 0.0
                service_time = max(prep, comp)
                cache.insert(batch_id)

            t_slow += service_time
            next_batch_slow += 1
            done_slow += 1

        gap = abs(done_fast - done_slow)
        peak_gap_batches = max(peak_gap_batches, gap)
        gap_trace.append(gap)

    total_fast = hits_fast + misses_fast
    total_slow = hits_slow + misses_slow
    total = total_fast + total_slow
    total_hits = hits_fast + hits_slow

    throughput_fast = done_fast / duration_s * 3600.0
    throughput_slow = done_slow / duration_s * 3600.0
    throughput_total = throughput_fast + throughput_slow

    return {
        "throughput_fast": throughput_fast,
        "throughput_slow": throughput_slow,
        "throughput_total": throughput_total,
        "hit_rate_fast": hits_fast / total_fast if total_fast else 0.0,
        "hit_rate_slow": hits_slow / total_slow if total_slow else 0.0,
        "hit_rate_total": total_hits / total if total else 0.0,
        "peak_gap_batches": peak_gap_batches,
        "avg_gap_batches": float(np.mean(gap_trace)) if gap_trace else 0.0,
        "evictions": cache.evictions,
    }


def run_sweep(
    prep_times,
    cache_capacities,
    t_comp_fast=0.10,
    t_comp_slow=0.30,
    duration_s=3600.0,
    batch_size_mb=70.0,
    compute_jitter=0.05,
    prep_jitter=0.10,
    base_seed=1234,
):
    batch_size_gb = batch_size_mb / 1024.0
    results = {}

    for cap in cache_capacities:
        cap_results = {
            "throughput_fast": [],
            "throughput_slow": [],
            "throughput_total": [],
            "hit_rate_fast": [],
            "hit_rate_slow": [],
            "hit_rate_total": [],
            "peak_gap_batches": [],
            "required_cache_gb": [],
            "evictions": [],
        }

        for i, prep_time in enumerate(prep_times):
            r = simulate_two_jobs(
                t_comp_fast=t_comp_fast,
                t_comp_slow=t_comp_slow,
                prep_time=prep_time,
                duration_s=duration_s,
                cache_capacity_batches=cap,
                compute_jitter=compute_jitter,
                prep_jitter=prep_jitter,
                seed=base_seed + 1000 * cap + i,
            )

            cap_results["throughput_fast"].append(r["throughput_fast"])
            cap_results["throughput_slow"].append(r["throughput_slow"])
            cap_results["throughput_total"].append(r["throughput_total"])
            cap_results["hit_rate_fast"].append(r["hit_rate_fast"])
            cap_results["hit_rate_slow"].append(r["hit_rate_slow"])
            cap_results["hit_rate_total"].append(r["hit_rate_total"])
            cap_results["peak_gap_batches"].append(r["peak_gap_batches"])
            cap_results["required_cache_gb"].append(r["peak_gap_batches"] * batch_size_gb)
            cap_results["evictions"].append(r["evictions"])

        for k in cap_results:
            cap_results[k] = np.array(cap_results[k])

        results[cap] = cap_results

    return results


def make_cache_capacity_figure():
    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    t_resnet18 = 0.044663904
    t_resnet50 = 0.33
    duration_hours = 1.0
    duration_s = duration_hours * 3600.0

    # Dense where the transition is interesting, coarse elsewhere
    prep_times = np.concatenate([

        np.linspace(0.0, 1, 11),
        # np.linspace(0.35, 1.0, 8),
    ])
    prep_times = np.sort(np.unique(prep_times))

    # Distinct capacities
    cache_capacities = [50000, 150000, 400000, 120000]

    batch_size_mb = 70.0

    results = run_sweep(
        prep_times=prep_times,
        cache_capacities=cache_capacities,
        t_comp_fast=t_resnet18,
        t_comp_slow=t_resnet50,
        duration_s=duration_s,
        batch_size_mb=batch_size_mb,
        compute_jitter=0.05,
        prep_jitter=0.10,
        base_seed=1234,
    )

    ref_cap = max(cache_capacities)
    required_cache_gb = results[ref_cap]["required_cache_gb"]

    # ------------------------------------------------------------------
    # Style
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11.5,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.linewidth": 1.5,
        "legend.fontsize": 9.8,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    c_fast = "#8c1515"
    c_slow = "#006d77"
    c_total = "#444444"

    capacity_colors = {
        50000:   "#b22222",
        150000:  "#e67e22",
        400000:  "#2a9d8f",
        120000: "#264653",
    }

    xticks = np.linspace(prep_times.min(), prep_times.max(), 6)

    # ------------------------------------------------------------------
    # Main 3-panel figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(8.9, 3.1))

    # (a) Throughput
    ax = axes[0]
    ax.plot(
        prep_times, results[ref_cap]["throughput_fast"],
        marker="o", markersize=4.6, lw=2.6, color=c_fast, label="ResNet-18"
    )
    ax.plot(
        prep_times, results[ref_cap]["throughput_slow"],
        marker="s", markersize=4.4, lw=2.6, color=c_slow, label="ResNet-50"
    )
    ax.plot(
        prep_times, results[ref_cap]["throughput_total"],
        marker="^", markersize=4.4, lw=2.3, linestyle="--", color=c_total, label="Total"
    )
    ax.set_title("(a) Throughput")
    ax.set_xlabel("Preprocessing Time per Batch (s)")
    ax.set_ylabel("Throughput (batches/hour)")
    ax.set_xlim(prep_times.min(), prep_times.max())
    ax.set_xticks(xticks)
    ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.55)
    ax.legend(frameon=True, loc="upper right", handlelength=1.5)

    # (b) Required cache
    ax = axes[1]
    ax.plot(
        prep_times, required_cache_gb,
        marker="D", markersize=4.6, lw=2.6, color=c_slow
    )
    ax.set_title("(b) Required cache")
    ax.set_xlabel("Preprocessing Time per Batch (s)")
    ax.set_ylabel("Required Cache (GB)")
    ax.set_xlim(prep_times.min(), prep_times.max())
    ax.set_xticks(xticks)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.55)

    x0, x1 = prep_times.min(), prep_times.max()
    ax.annotate(
        "Lower preprocessing time\nincreases inter-job skew",
        xy=(prep_times[0], required_cache_gb[0]),
        xytext=(x0 + 0.38 * (x1 - x0), required_cache_gb[0] * 0.72),
        textcoords="data",
        fontsize=8.6,
        color="0.25",
        arrowprops=dict(arrowstyle="-", lw=0.9, color="0.35"),
    )

    # (c) Reuse hit rate vs cache capacity
    ax = axes[2]
    for cap in cache_capacities:
        ax.plot(
            prep_times,
            results[cap]["hit_rate_total"],
            lw=2.6,
            color=capacity_colors[cap],
            label=f"{cap} batches"
        )
    ax.set_title("(c) Realized reuse")
    ax.set_xlabel("Preprocessing Time per Batch (s)")
    ax.set_ylabel("Overall reuse hit rate")
    ax.set_xlim(prep_times.min(), prep_times.max())
    ax.set_xticks(xticks)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.55)
    ax.legend(frameon=True, loc="upper left", title="Cache capacity")

    plt.tight_layout(pad=0.45, w_pad=1.1)
    plt.savefig("fig_motivation_cache_sweep.pdf", bbox_inches="tight", transparent=True)
    plt.show()
    plt.close()

    # ------------------------------------------------------------------
    # Optional single-panel export for hit-rate plot
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.65, 2.8))
    for cap in cache_capacities:
        ax.plot(
            prep_times,
            results[cap]["hit_rate_total"],
            lw=2.8,
            color=capacity_colors[cap],
            label=f"{cap} batches"
        )
    ax.set_xlabel("Preprocessing Time per Batch (s)")
    ax.set_ylabel("Overall reuse hit rate")
    ax.set_xlim(prep_times.min(), prep_times.max())
    ax.set_xticks(xticks)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.55)
    ax.legend(frameon=True, loc="upper left", title="Cache capacity")
    plt.tight_layout(pad=0.25)
    plt.savefig("fig_hit_rate_vs_prep_cache_sweep.pdf", bbox_inches="tight", transparent=True)
    plt.close()

    # ------------------------------------------------------------------
    # Optional single-panel export for evictions
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.65, 2.8))
    for cap in cache_capacities:
        ax.plot(
            prep_times,
            results[cap]["evictions"],
            lw=2.8,
            color=capacity_colors[cap],
            label=f"{cap} batches"
        )
    ax.set_xlabel("Preprocessing Time per Batch (s)")
    ax.set_ylabel("Evictions")
    ax.set_xlim(prep_times.min(), prep_times.max())
    ax.set_xticks(xticks)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.55)
    ax.legend(frameon=True, loc="upper left", title="Cache capacity")
    plt.tight_layout(pad=0.25)
    plt.savefig("fig_evictions_vs_prep_cache_sweep.pdf", bbox_inches="tight", transparent=True)
    plt.close()

    # ------------------------------------------------------------------
    # Text summary
    # ------------------------------------------------------------------
    print("\n=== Summary at selected preprocessing times ===")
    selected_indices = [0, len(prep_times)//2, len(prep_times)-1]
    for idx in selected_indices:
        prep = prep_times[idx]
        print(f"\nprep_time = {prep:.2f}s")
        for cap in cache_capacities:
            r = results[cap]
            print(
                f"  cap={cap:4d} | "
                f"total thr={r['throughput_total'][idx]:7.1f} batches/hr | "
                f"hit rate={r['hit_rate_total'][idx]:.3f} | "
                f"evictions={int(r['evictions'][idx])}"
            )


if __name__ == "__main__":
    make_cache_capacity_figure()