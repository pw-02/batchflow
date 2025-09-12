import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker as mtick

# ---------------------------
# Global style
# ---------------------------
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 13,
    "font.size": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

# ---------------------------
# Table data
# ---------------------------
# data = [
#     # Workload, System, Throughput, CostEff, CacheHit, CPU, GPU
#     ("ImageNet", "BatchFlow", 2434, 709884.0, 98.1, 37.7, 75.8),
#     ("ImageNet", "TensorSocket", 973, 283737.0, 75.2, 25.7, 49.6),
#     ("ImageNet", "CoorDL", 966, 281695.0, 74.5, 45.7, 36.4),
#     ("OpenImages", "BatchFlow", 2378, 693034.0, 98.2, 49.5, 67.4),
#     ("OpenImages", "TensorSocket", 970, 282862.0, 74.6, 27.1, 35.7),
#     ("OpenImages", "CoorDL", 936, 272848.0, 69.0, 62.4, 27.2),
#     ("COCO", "BatchFlow", 958, 279455.0, 106.2, 60.8, 42.0),
#     ("COCO", "TensorSocket", 758, 221288.0, 75.6, 26.8, 35.5),
#     ("COCO", "CoorDL", 477, 139223.0, 85.7, 64.1, 29.4),
# ]
data = [
    # Workload, System, Throughput (batches/sec), CostEff (batches/$), CacheHit, CPU, GPU
    ("ImageNet", "BatchFlow", 19.0, 5546.0, 98.1, 37.7, 75.8),
    ("ImageNet", "TensorSocket", 7.6, 2217.0, 75.2, 25.7, 49.6),
    ("ImageNet", "CoorDL", 7.5, 2200.0, 74.5, 45.7, 36.4),
    ("OpenImages", "BatchFlow", 18.6, 5414.0, 98.2, 49.5, 67.4),
    ("OpenImages", "TensorSocket", 7.6, 2210.0, 74.6, 27.1, 35.7),
    ("OpenImages", "CoorDL", 7.3, 2132.0, 69.0, 62.4, 27.2),
    ("COCO", "BatchFlow", 7.5, 2182.0, 106.2, 60.8, 42.0),
    ("COCO", "TensorSocket", 5.9, 1728.0, 75.6, 26.8, 35.5),
    ("COCO", "CoorDL", 3.7, 1087.0, 85.7, 64.1, 29.4),
]



df = pd.DataFrame(data, columns=["Workload","System","Throughput","CostEff","CacheHit","CPU","GPU"])

# ---------------------------
# Styles per system
# ---------------------------
styles = {
    "BatchFlow": {"color": "#000000", "hatch": "//"},
    "TensorSocket": {"color": "#EB9B07", "hatch": ".."},
    "CoorDL": {"color": "#A3B6CE", "hatch": ""},
}

# ---------------------------
# Plot helper
# ---------------------------
def plot_metric(df, metric, ylabel, savepath=None, percent=False):
    workloads = df["Workload"].unique()
    systems = styles.keys()
    x = np.arange(len(workloads))
    bar_width = 0.25

    fig, ax = plt.subplots(figsize=(5.2,3.2))

    for j, sys in enumerate(systems):
        vals = []
        for wl in workloads:
            vals.append(df[(df.Workload==wl)&(df.System==sys)][metric].values[0])
        ax.bar(
            x + (j - len(systems)/2) * bar_width + bar_width/2,
            vals,
            width=bar_width,
            label=sys,
            color=styles[sys]["color"],
            edgecolor="black",
            hatch=styles[sys]["hatch"],
            linewidth=0.8,
        )

    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(workloads, rotation=20, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.6)

    if percent:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())

    ax.legend(frameon=True, framealpha=0.9)
    fig.tight_layout(pad=0.3)

    if savepath:
        plt.savefig(savepath, bbox_inches="tight", dpi=300, transparent=True)
    plt.show()

# ---------------------------
# Generate plots
# ---------------------------
plot_metric(df, "Throughput", "Throughput (batches/s)", "throughput.pdf")
plot_metric(df, "CostEff", "Cost Efficiency (batches/$)", "costeff.pdf")
plot_metric(df, "CacheHit", "Cache Hit Rate (%)", "cachehit.pdf", percent=True)
plot_metric(df, "CPU", "CPU Utilization (%)", "cpu.pdf", percent=True)
plot_metric(df, "GPU", "GPU Utilization (%)", "gpu.pdf", percent=True)
