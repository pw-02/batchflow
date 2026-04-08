import matplotlib.pyplot as plt
import numpy as np
from data import workloads

# --- Custom system appearance map ---
coordl_label = "CoorDL"
tensorsocket_label = "TensorSocket"
batchflow_label = "BatchFlow"
pytorch_label = "PyTorch"
ideal_label = "Ideal"

visual_map_plot = {
    coordl_label:       {"color": "#A3B6CE", "hatch": ""},
    tensorsocket_label: {"color": "#EB9B07", "hatch": ""},
    batchflow_label:    {"color": "#127A7A", "hatch": ""},
    ideal_label:        {"color": "#555555", "hatch": ""},
    pytorch_label:      {"color": "#CCCCCC", "hatch": ""},
}

# --- Matplotlib style for publication ---
# Sized for ONE row in a stacked figure inside a double-column paper
plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.linewidth": 1.0,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# --- Prepare figure ---
workload_ids = sorted(workloads.keys())

# Final width should be close to double-column text width.
# Height is intentionally short since this is only one row of a larger stacked figure.
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.55), sharey=True)

# Collect the exact system order as they appear
ordered_systems = []
for wid in workload_ids:
    for sys in workloads[wid]["dataloader_systems"].keys():
        if sys not in ordered_systems:
            ordered_systems.append(sys)

bar_width = 0.58

# Avoid mutating original data structure
filtered_workloads = {}
for wid in workload_ids:
    filtered_workloads[wid] = {
        **workloads[wid],
        "dataloader_systems": {
            sys: vals
            for sys, vals in workloads[wid]["dataloader_systems"].items()
            if sys != ideal_label
        },
    }

# --- Plot each workload ---
for i, wid in enumerate(workload_ids):
    ax = axes[i]
    wdata = filtered_workloads[wid]
    systems = list(wdata["dataloader_systems"].keys())

    x = np.arange(len(systems))

    for xi, sys in zip(x, systems):
        props = visual_map_plot.get(sys, {"color": "#999999", "hatch": ""})
        throughput = wdata["dataloader_systems"][sys]["aggregate_metrics"]["throughput"]

        ax.bar(
            xi,
            throughput,
            color=props["color"],
            hatch=props["hatch"],
            edgecolor="black",
            linewidth=1.0,
            width=bar_width,
            zorder=3,
        )

    # Center the workload label beneath the bar group
    ax.set_xticks([np.mean(x)])
    ax.set_xticklabels([wdata["task"]], ha="center")

    if i == 0:
        ax.set_ylabel("Throughput\n(batches/s)", labelpad=2)

    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)

    # Cleaner paper-style axes
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# --- Shared legend following plotted order ---
handles, labels = [], []
for sys in ordered_systems:
    if sys == ideal_label:
        continue
    if sys in visual_map_plot:
        style = visual_map_plot[sys]
        patch = plt.Rectangle(
            (0, 0), 1, 1,
            facecolor=style["color"],
            hatch=style["hatch"],
            edgecolor="black",
            linewidth=0.8,
        )
        handles.append(patch)
        labels.append(sys)

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=len(labels),
    frameon=True,
    bbox_to_anchor=(0.5, 1.10),
    columnspacing=0.8,
    handletextpad=0.4,
    borderpad=0.3,
)

# --- Layout and save ---
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig("fig_throughput.pdf", bbox_inches="tight", pad_inches=0.01)
plt.show()