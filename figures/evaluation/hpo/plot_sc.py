import matplotlib.pyplot as plt
import numpy as np
from data import hpo_results

pytorch_label = "PyTorch"
coordl_label = "CoorDL"
batchflow_label = "BatchFlow"
tensorsocket_label = "TensorSocket"
ideal_label = "Ideal"

# --- Appearance Map ---
visual_map_plot = {
    coordl_label:       {"color": "#A3B6CE", "hatch": ""},
    tensorsocket_label: {"color": "#EB9B07", "hatch": ""},
    batchflow_label:    {"color": "#127A7A", "hatch": ""},
    pytorch_label:      {"color": "#CCCCCC", "hatch": ""},
    ideal_label:        {"color": "#555555", "hatch": ""},
}

# Shorter labels
model_label_map = {
    "MobileNetV3": "MobileNet\nV3",
    "ResNet18": "RN18",
    "ResNet50": "RN50",
    "ShuffleNetV2": "ShuffleNet\nV2",
}

loaders = [coordl_label, tensorsocket_label, batchflow_label, ideal_label]

# --- Matplotlib style ---
plt.rcParams.update({
    "font.size": 8,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.linewidth": 1.0,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# --- Data ---
models = list(hpo_results.keys())
model_labels = [model_label_map.get(m, m) for m in models]

throughput_data = np.array([
    [hpo_results[m]["Throughput"][loader] for loader in loaders]
    for m in models
])

# --- Plot ---
fig, ax = plt.subplots(figsize=(3.4, 2.4))

# Add spacing between groups (important)
x = np.arange(len(models)) * 1.2

bar_width = 0.18

for i, loader in enumerate(loaders):
    props = visual_map_plot.get(loader, {"color": "#999999", "hatch": ""})
    ax.bar(
        x + i * bar_width,
        throughput_data[:, i],
        width=bar_width,
        color=props["color"],
        hatch=props["hatch"],
        edgecolor="black",
        linewidth=0.9,
        label=loader,
        zorder=3,
    )

# --- Axes ---
ax.set_xticks(x + bar_width * (len(loaders) - 1) / 2)
ax.set_xticklabels(model_labels, rotation=25, ha="right")  # <-- key fix

ax.set_ylabel("Throughput\n(batches/s)", labelpad=2)
ax.set_ylim(0, 30)

ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# --- Legend (inside, clean) ---
ax.legend(
    loc="upper right",
    frameon=True,
    ncol=2,
    borderpad=0.3,
    handletextpad=0.4,
)

plt.tight_layout()
plt.savefig("fig_throughput_hpo.pdf", bbox_inches="tight", pad_inches=0.01)
plt.show()