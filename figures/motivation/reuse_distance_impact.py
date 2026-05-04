import numpy as np
import matplotlib.pyplot as plt

from matplotlib.ticker import FuncFormatter
def thousands_formatter(x, pos):
    if x >= 1000:
        return f"{x/1000:.0f}K"
    else:
        return f"{x:.0f}"
    
def main():
    # ------------------------------------------------------------
    # Simulation parameters
    # ------------------------------------------------------------
    t_resnet18 = 0.1  # per-batch compute time (s)
    t_resnet50 = 0.3
    training_hours = 1
    total_time = training_hours * 3600
    stall_values = np.linspace(0.0, 1.0, 11)
    batch_size_MB = 70.0
    batch_size_GB = batch_size_MB / 1024.0

    # ------------------------------------------------------------
    # Compute throughput and cache growth
    # ------------------------------------------------------------
    throughput_18, throughput_50 = [], []
    peak_batches, peak_cache_GB = [], []
    time_axis = np.linspace(0, total_time, 2000)

    for stall in stall_values:
        throughput_18.append(1.0 / (t_resnet18 + stall))
        throughput_50.append(1.0 / (t_resnet50 + stall))
        tA, tB = t_resnet18 + stall, t_resnet50 + stall
        jobA = time_axis / tA
        jobB = time_axis / tB
        backlog = np.maximum(jobA - jobB, 0)
        peak_batches.append(backlog.max())
        peak_cache_GB.append(backlog.max() * batch_size_GB)

    # ------------------------------------------------------------
    # Shared visual style (optimized for side-by-side plots)
    # ------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        # "font.serif": ["Times New Roman", "Libertine"],
        "font.size": 12,              # slightly larger than default
        "axes.labelsize": 12.5,
        "axes.titlesize": 13,
        "axes.linewidth": 1.1,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
         "axes.linewidth": 1.75,
        # "figure.dpi": 400,
        # "savefig.dpi": 450,
        # "pdf.fonttype": 42,
        # "ps.fonttype": 42,
    })

    # ------------------------------------------------------------
    # (A) Throughput vs. Stall
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.6, 2.7))  # smaller width, same ratio

    ax.plot(
        stall_values, np.array(throughput_18) * 3600,
        marker='o', markersize=5.8, lw=3.6,
        color="#8c1515", label="ResNet-18"
    )
    ax.plot(
        stall_values, np.array(throughput_50) * 3600,
        marker='s', markersize=5.8, lw=3.6,
        color="#006d77", label="ResNet-50"
    )

    ax.set_xlabel("Data stall per mini-batch (s)")
    ax.set_ylabel("Throughput (Batches/hour)")
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.5)
    ax.legend(frameon=True, loc="upper left", handlelength=1.8)
    # ax.set_xlim(0, 1.0)
    ax.set_xlim(1.0, 0.0)

#     ax.tick_params(direction="out", length=4, width=0.8)

    #format y axi as theya re thousands
    ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))

    plt.tight_layout(pad=0.25)
    plt.savefig("fig_throughput_vs_stall.pdf", bbox_inches="tight", transparent=True)
    plt.show()
    plt.close()

  # ------------------------------------------------------------
    # (B) Cache Growth vs. Stall (batches/hour, annotated with GB/hour)
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.6, 2.7))

    cache_growth_batches = np.array(peak_batches) / training_hours
    cache_growth_GB = np.array(peak_cache_GB) / training_hours

    ax.plot(
        stall_values, cache_growth_GB,
        marker='D', markersize=5.8, lw=3.6,
        color="#006d77", label="Cache Growth"
    )

    ax.set_xlabel("Data stall per mini-batch (s)")
    ax.set_ylabel("Cache Growth (GB/hour)")
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.5)
    # ax.set_xlim(0, 1.0)
    ax.set_xlim(1.0, 0.0)

    ax.tick_params(direction="out", length=4, width=0.8)
    ax.legend(frameon=True, loc="upper left", handlelength=1.6)
#     ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))

#     # --- Annotate with number of batches ---
#     for x, gb, batches in zip(stall_values, cache_growth_GB, cache_growth_batches):
#         ax.text(
#             x, gb * 1.02, f"{int(batches):,} batches",
#             ha="center", va="bottom", fontsize=9, color="dimgray"
#         )

    plt.tight_layout(pad=0.25)
    plt.savefig("fig_cache_growth_gb_annotated.pdf", bbox_inches="tight", transparent=True)
    plt.show()
    plt.close()

if __name__ == "__main__":
    main()