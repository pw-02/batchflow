import matplotlib.pyplot as plt
import numpy as np
from data import hpo_results

coordl_label = "CoorDL"
tensorsocket_label = "TensorSocket"
batchflow_label = "BatchFlow"
ideal_label = "Ideal"

loaders = [
    coordl_label,
    tensorsocket_label,
    batchflow_label,
    ideal_label,
]

visual_map_plot = {
    coordl_label:       {"color": "#A3B6CE"},
    tensorsocket_label: {"color": "#EB9B07"},
    batchflow_label:    {"color": "#127A7A"},
    ideal_label:        {"color": "#555555"},
}

model_label_map = {
    "MobileNetV3": "MobileNetV3",
    "ResNet18": "ResNet-18",
    "ResNet50": "ResNet-50",
    "ViT-S": "ViT-S",
    "ALBEF (2 vision layers)": "ALBEF",
}

plt.rcParams.update({
    "font.size": 8,
    "font.family": "serif",
    # "font.serif": ["Linux Libertine", "Libertine", "Times New Roman", "Times"],
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.linewidth": 0.8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

models = list(hpo_results.keys())
model_labels = [model_label_map.get(m, m) for m in models]

throughput_data = np.array([
    [
        hpo_results[m]["Throughput"][loader]
        for loader in loaders
    ]
    for m in models
])

fig, ax = plt.subplots(figsize=(3.4, 2.15))

x = np.arange(len(models))
bar_width = 0.17

# Center the 4-bar groups around each x position
offsets = (
    np.arange(len(loaders)) - (len(loaders) - 1) / 2
) * bar_width

for i, loader in enumerate(loaders):
    ax.bar(
        x + offsets[i],
        throughput_data[:, i],
        width=bar_width,
        color=visual_map_plot[loader]["color"],
        edgecolor="black",
        linewidth=0.7,
        label=loader,
        zorder=3,
    )

ax.set_xticks(x)
# ax.set_xticklabels(model_labels)
ax.set_xticklabels(model_labels, rotation=20, ha="right")  # <-- key fix


ax.set_ylabel("Throughput\n(batches/s)", labelpad=3)

ax.set_ylim(0, 25)
ax.set_yticks(np.arange(0, 26, 5))

ax.grid(
    axis="y",
    linestyle="--",
    linewidth=0.45,
    alpha=0.45,
    zorder=0,
)
ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.set_xlim(-0.55, len(models) - 0.45)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.16),
    ncol=4,
    frameon=False,
    columnspacing=0.9,
    handlelength=1.1,
    handletextpad=0.35,
)

fig.subplots_adjust(
    left=0.16,
    right=0.99,
    bottom=0.18,
    top=0.82,
)

plt.savefig(
    "fig6_throughput1.pdf",
    bbox_inches="tight",
    pad_inches=0.02,
)

plt.show()