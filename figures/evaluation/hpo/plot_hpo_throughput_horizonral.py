import matplotlib.pyplot as plt
import numpy as np
from data import hpo_results

pytorch_label = "PyTorch"
coordl_label = "CoordL"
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

# Shorter labels for paper figures
model_label_map = {
    "MobileNetV3": "MobileNet",
    "ResNet18": "RN18",
    "ResNet50": "RN50",
    "ShuffleNetV2": "ShuffleNet",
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

# --- Data prep ---
models = list(hpo_results.keys())
model_labels = [model_label_map.get(m, m) for m in models]

throughput_data = np.array([
    [hpo_results[m]["Throughput"][loader] for loader in loaders]
    for m in models
])

# --- Horizontal grouped bar chart ---
fig, ax = plt.subplots(figsize=(3.4, 2.35))

y = np.arange(len(models))
bar_height = 0.18
offsets = (np.arange(len(loaders)) - (len(loaders) - 1) / 2) * bar_height

for i, loader in enumerate(loaders):
    props = visual_map_plot.get(loader, {"color": "#999999", "hatch": ""})
    ax.barh(
        y + offsets[i],
        throughput_data[:, i],
        height=bar_height,
        color=props["color"],
        hatch=props["hatch"],
        edgecolor="black",
        linewidth=0.9,
        zorder=3,
        label=loader,   # <-- this is what your legend needs
    )

# --- Axes ---
ax.set_yticks(y)
ax.set_yticklabels(model_labels)
ax.set_xlabel("Throughput (batches/s)", labelpad=2)
ax.set_xlim(0, 30)

ax.grid(axis="x", linestyle="--", linewidth=0.4, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# --- Legend ---
ax.legend(
    # loc="center right",
    frameon=True,
    ncol=1,
    # borderpad=0.3,
    # handletextpad=0.4,
)

plt.tight_layout()
plt.savefig("fig_throughput_hpo.pdf", bbox_inches="tight", pad_inches=0.01)
plt.show()