import matplotlib.pyplot as plt
import numpy as np
from data import workloads

# --- Custom system appearance map ---
coordl_label = "CoorDL"
tensorsocket_label = "TensorSocket"
batchflow_label = "BatchFlow"
pytorch_label = "PyTorch"
ideal_label = "Ideal"

# visual_map_plot = {
#     coordl_label: {"color": "#A3B6CE", "hatch": ""},
#     tensorsocket_label: {"color": "#EB9B07", "hatch": ""},
#     batchflow_label: {"color": "#127A7A", "hatch": ""},
#     pytorch_label: {"color": "#e0e1e1", "hatch": ""},
#     ideal_label: {"color": "#555555", "hatch": ""},

#     # tfdata_label: {"color": "#91cf60", "hatch": ""},
# }
visual_map_plot = {
    coordl_label:       {"color": "#A3B6CE", "hatch": ""},
    tensorsocket_label: {"color": "#EB9B07", "hatch": ""},
    batchflow_label:    {"color": "#127A7A", "hatch": ""},
    ideal_label:        {"color": "#555555", "hatch": ""},
    pytorch_label:      {"color": "#CCCCCC", "hatch": ""},
}
# visual_map_plot = {
#     pytorch_label:      {"color": "#e6e6e6", "hatch": ""},
#     coordl_label:       {"color": "#b5c7d3", "hatch": ""},
#     tensorsocket_label: {"color": "#7a9eb2", "hatch": ""},   # medium blue
#     batchflow_label:    {"color": "#2f667c", "hatch": ""},   # dark teal
#     ideal_label:        {"color": "#555555", "hatch": ""},   # near-black
# }

# --- Matplotlib style for publication ---
plt.rcParams.update({
    "font.size": 14,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times New Roman", "Times"],
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "axes.linewidth": 1.25,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# --- Prepare figure ---
workload_ids = sorted(workloads.keys())
fig, axes = plt.subplots(1, 3, figsize=(10.3, 3), sharey=True)

# Collect the *exact* system order as they appear
ordered_systems = []
for wid in workload_ids:
    for sys in workloads[wid]["dataloader_systems"].keys():
        if sys not in ordered_systems:
            ordered_systems.append(sys)

bar_width = 0.60

for wid in workload_ids:
    if "Ideal" in workloads[wid]["dataloader_systems"]:
        del workloads[wid]["dataloader_systems"]["Ideal"]
# --- Plot each workload ---
for i, wid in enumerate(workload_ids):
    ax = axes[i]
    wdata = workloads[wid]
    systems = list(wdata["dataloader_systems"].keys())
    throughputs = [
        wdata["dataloader_systems"][sys]["aggregate_metrics"]["throughput"]
        for sys in systems
    ]

    # Bar chart — custom colors & hatches
    x = np.arange(len(systems))
    for xi, sys in zip(x, systems):
        props = visual_map_plot.get(sys, {"color": "#999999", "hatch": ""})
        ax.bar(xi, wdata["dataloader_systems"][sys]["aggregate_metrics"]["throughput"],
               color=props["color"], hatch=props["hatch"], edgecolor="black", linewidth=2.0,
               width=bar_width, zorder=3)

    # --- Axis labels and formatting ---
    ax.set_xticks([np.mean(x)])
    ax.set_xticklabels([wdata["task"]], ha="center")
    if i == 0:
        ax.set_ylabel("Throughput (batches/s)", labelpad=4)
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    # ax.set_ylim(bottom=0)
    # ax.set_title(f"{wdata['dataset']}", weight="semibold", pad=2)
    # for spine in ["top", "right"]:
    #     ax.spines[spine].set_visible(False)


# --- Shared legend following actual plotted order ---
handles, labels = [], []
for sys in ordered_systems:
    #remove ideal from legend
    if sys == "Ideal":
        continue

    if sys in visual_map_plot:
        style = visual_map_plot[sys]
        patch = plt.Rectangle((0, 0), 1, 1,
                              facecolor=style["color"],
                              hatch=style["hatch"],
                              edgecolor="black",
                              linewidth=0.4)
        handles.append(patch)
        labels.append(sys)

fig.legend(handles, labels,
           loc="upper center", ncol=len(labels),
             frameon=True,
           bbox_to_anchor=(0.5, 1.12)
           )

# --- Layout and save ---
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("fig_throughput_tnr.pdf", bbox_inches="tight", pad_inches=0.03)
plt.show()
