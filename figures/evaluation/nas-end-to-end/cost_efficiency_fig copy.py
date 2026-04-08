import matplotlib.pyplot as plt
import numpy as np
from data import workloads
from matplotlib.ticker import FuncFormatter
import csv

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

def thousands_formatter(x, pos):
    if x >= 1000:
        return f"{x/1000:.0f}K"
    return f"{x:.0f}"

# --- Matplotlib style for publication ---
plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.linewidth": 1.0,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# --- Experiment setup ---
COST_PER_HOUR = 12.24
SECONDS_PER_HOUR = 3600
COST_PER_HOUR_FOR_BATCHFLOW = 12.24 + (2.04 * 2) + 0.477

bar_width = 0.58

# --- Prepare figure ---
workload_ids = sorted(workloads.keys())
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.5), sharey=True)

# Avoid mutating original workloads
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

# --- Save raw data ---
raw_data = []

# --- Plot each workload ---
for i, wid in enumerate(workload_ids):
    ax = axes[i]
    wdata = filtered_workloads[wid]
    systems = list(wdata["dataloader_systems"].keys())

    cost_efficiency = []
    for sys in systems:
        throughput = wdata["dataloader_systems"][sys]["aggregate_metrics"]["throughput"]
        if sys == batchflow_label:
            eff = (throughput * SECONDS_PER_HOUR) / COST_PER_HOUR_FOR_BATCHFLOW
        else:
            eff = (throughput * SECONDS_PER_HOUR) / COST_PER_HOUR
        cost_efficiency.append(eff)

    # Save raw data
    for sys, eff in zip(systems, cost_efficiency):
        raw_data.append([wdata["task"], sys, eff])

    # Bars
    x = np.arange(len(systems))
    for xi, sys, eff in zip(x, systems, cost_efficiency):
        props = visual_map_plot.get(sys, {"color": "#999999", "hatch": ""})
        ax.bar(
            xi, eff,
            color=props["color"],
            hatch=props["hatch"],
            edgecolor="black",
            linewidth=1.0,
            width=bar_width,
            zorder=3,
        )

    # Labels
    ax.set_xticks([np.mean(x)])
    ax.set_xticklabels([wdata["task"]], ha="center")

    if i == 0:
        ax.set_ylabel("Cost Efficiency\n(batches/$)", labelpad=2)

    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    ax.set_ylim(0, 4500)

    # Clean axes
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# --- Layout and save (no legend → tighter top) ---
plt.tight_layout(rect=[0, 0, 1, 1])
plt.savefig("fig_cost_efficiency.pdf", bbox_inches="tight", pad_inches=0.01)
plt.show()

# --- Save CSV ---
with open("raw_cost_efficiency_data.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Workload", "System", "Cost Efficiency (batches/$)"])
    writer.writerows(raw_data)

print("Raw data saved to 'raw_cost_efficiency_data.csv'.")