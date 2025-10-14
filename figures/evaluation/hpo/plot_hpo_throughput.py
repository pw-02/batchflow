import matplotlib.pyplot as plt
import numpy as np
import matplotlib
from data import hpo_results

pytorch_label = "PyTorch Dataloader"
coordl_label = "CoordL"
batchflow_label = "BatchFlow"
tensorsocket_label = "TensorSocket"
ideal_label = "Ideal"

mobilenet_label = "MobileNetV3"
resnet18_label = "ResNet18"
resnet50_label = "ResNet50"
shufflenet_label = "ShuffleNetV2"
# --- Appearance Map ---
visual_map_plot = {
    coordl_label: {"color": "#A3B6CE", "hatch": ""},
    tensorsocket_label: {"color": "#EB9B07", "hatch": ""},
    batchflow_label: {"color": "#127A7A", "hatch": ""},
    pytorch_label: {"color": "#e0e1e1", "hatch": ""},
    ideal_label: {"color": "#555555", "hatch": ""},
}

# --- Matplotlib style ---
plt.rcParams.update({
    "font.size": 13,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.linewidth": 1.2,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# --- Plot ---
models = list(hpo_results.keys())
loaders = [pytorch_label, coordl_label, tensorsocket_label, batchflow_label, ideal_label]

throughput_data = np.array([
    [hpo_results[m]["Throughput"][loader] for loader in loaders] for m in models
])

x = np.arange(len(models))
bar_width = 0.15

fig, ax = plt.subplots(figsize=(8, 3.2))

for i, loader in enumerate(loaders):
    props = visual_map_plot.get(loader, {"color": "#999999", "hatch": ""})
    ax.bar(x + i * bar_width, throughput_data[:, i],
           width=bar_width, color=props["color"], hatch=props["hatch"],
           edgecolor="black", linewidth=1.2, label=loader, zorder=3)

# --- Axes ---
ax.set_xticks(x + bar_width * (len(loaders) - 1) / 2)
ax.set_xticklabels(models, rotation=0)
ax.set_ylabel("Throughput (batches/s)")
ax.set_ylim(bottom=0)
ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7, zorder=0)

# --- Legend ---
ax.legend(frameon=True, loc="upper center", ncol=len(loaders),
          bbox_to_anchor=(0.5, 1.25))

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("fig_throughput_hpo.pdf", bbox_inches="tight", pad_inches=0.05)
plt.show()