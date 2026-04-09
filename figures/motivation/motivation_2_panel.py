import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def thousands_formatter(x, pos):
    if x >= 1000:
        return f"{x/1000:.0f}K"
    return f"{x:.0f}"


def simulate_two_jobs(
    t_fast,
    t_slow,
    prep_time,
    duration_s=3600,
    batch_size_gb=70.0 / 1024.0,
):
    """
    Perfect-reuse model:
    - No cache limit
    - Measure max backlog between jobs
    """

    tA = max(t_fast, prep_time)
    tB = max(t_slow, prep_time)

    time_axis = np.linspace(0, duration_s, 2000)

    jobA = time_axis / tA
    jobB = time_axis / tB

    backlog = np.maximum(jobA - jobB, 0)

    peak_batches = backlog.max()
    required_cache_gb = peak_batches * batch_size_gb

    throughput_A = (1.0 / tA) * 3600
    throughput_B = (1.0 / tB) * 3600

    return throughput_A, throughput_B, required_cache_gb


def main():
    # ------------------------------------------------------------
    # Parameters (UPDATED MODELS)
    # ------------------------------------------------------------
    t_shufflenet = 0.06   # fast
    t_vgg16 = 0.58        # slow

    prep_times = np.concatenate([
        np.linspace(0.0, 0.3, 20),
        np.linspace(0.35, 1.0, 8)
    ])
    prep_times = np.sort(prep_times)

    duration_s = 3600
    batch_size_gb = 70.0 / 1024.0

    th_fast, th_slow, cache_req = [], [], []

    # ------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------
    for p in prep_times:
        a, b, c = simulate_two_jobs(
            t_shufflenet,
            t_vgg16,
            p,
            duration_s,
            batch_size_gb
        )
        th_fast.append(a)
        th_slow.append(b)
        cache_req.append(c)

    th_fast = np.array(th_fast)
    th_slow = np.array(th_slow)
    cache_req = np.array(cache_req)

    # ------------------------------------------------------------
    # Plot style
    # ------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.linewidth": 1.5,
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0))

    # ------------------------------------------------------------
    # (a) Throughput
    # ------------------------------------------------------------
    ax = axes[0]
    ax.plot(prep_times, th_fast, lw=2.8, label="ShuffleNet")
    ax.plot(prep_times, th_slow, lw=2.8, label="VGG16")

    ax.set_title("(a) Throughput")
    ax.set_xlabel("Data Loading Time per Batch (s)")
    ax.set_ylabel("Throughput (batches/hour)")
    ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()

    # ------------------------------------------------------------
    # (b) Required Cache (Perfect Reuse)
    # ------------------------------------------------------------
    ax = axes[1]
    ax.plot(prep_times, cache_req, lw=2.8)

    ax.set_title("(b) Required Cache for Perfect Reuse")
    ax.set_xlabel("Data Loading Time per Batch (s)")
    ax.set_ylabel("Cache Required (GB)")
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig("fig_motivation_two_panel.pdf", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()