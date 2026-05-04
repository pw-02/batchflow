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
    else:
        return f"{x:.0f}"

# --- Matplotlib style for publication ---
plt.rcParams.update({
    "font.size": 14,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "axes.linewidth": 1.25,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# --- Experiment setup ---
COST_PER_HOUR = 12.24   # USD per hour for EC2 instance
SECONDS_PER_HOUR = 3600
COST_PER_HOUR_FOR_BATCHFLOW = 12.24 + (2.04 * 2) +  0.477

bar_width = 0.6
# --- Prepare figure ---
workload_ids = sorted(workloads.keys())

fig, axes = plt.subplots(1, 3, figsize=(10.4, 3), sharey=True)

# Remove ideal from workload systems
for wid in workload_ids:
    if "Ideal" in workloads[wid]["dataloader_systems"]:
        del workloads[wid]["dataloader_systems"]["Ideal"]

# --- Prepare raw data list to save ---
raw_data = []

# --- Plot each workload ---
for i, wid in enumerate(workload_ids):
    ax = axes[i]
    wdata = workloads[wid]
    systems = list(wdata["dataloader_systems"].keys())

    # Compute cost efficiency (batches per dollar)
    cost_efficiency = []
    for sys in systems:
        if sys == batchflow_label:
            throughput = wdata["dataloader_systems"][sys]["aggregate_metrics"]["throughput"]
            efficiency = (throughput * SECONDS_PER_HOUR) / COST_PER_HOUR_FOR_BATCHFLOW
            cost_efficiency.append(efficiency)
        else:
            throughput = wdata["dataloader_systems"][sys]["aggregate_metrics"]["throughput"]
            efficiency = (throughput * SECONDS_PER_HOUR) / COST_PER_HOUR
            cost_efficiency.append(efficiency)

    # Save the raw data (system, workload, cost efficiency)
    for sys, eff in zip(systems, cost_efficiency):
        raw_data.append([wdata["task"], sys, eff])

    # Bar chart — custom colors & hatches
    x = np.arange(len(systems))
    for xi, sys in zip(x, systems):
        props = visual_map_plot.get(sys, {"color": "#999999", "hatch": ""})
        ax.bar(xi, cost_efficiency[systems.index(sys)],
               color=props["color"], hatch=props["hatch"],
               edgecolor="black", linewidth=2.0,
               width=bar_width
               )

    # --- Axis labels and formatting ---
    ax.set_xticks([np.mean(x)])
    ax.set_xticklabels([wdata["task"]], ha="center")
    if i == 0:
        ax.set_ylabel("Cost Efficiency (batches/$)", labelpad=4)
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0, top=4500)

    ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))

# --- Layout and save ---
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("fig_cost_efficiency.pdf", bbox_inches="tight", pad_inches=0.03)
plt.show()

# --- Save raw data to a CSV file ---
with open("raw_cost_efficiency_data.csv", mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Workload", "System", "Cost Efficiency (batches/$)"])  # Header row
    writer.writerows(raw_data)

print("Raw data saved to 'raw_cost_efficiency_data.csv'.")
