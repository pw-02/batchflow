import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# --- Typography / style ---
matplotlib.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 15,
    "font.size": 15,
    "legend.fontsize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "axes.linewidth": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

# Labels
coordl_label = "ReCoorDL"
pytorch_label = "Indep"
batchflow_label = "BatchFlow"
optimal_label = "Ideal"

# Visual map
visual_map_plot = {
    coordl_label: {"color": "#A3B6CE"},
    pytorch_label: {"color": "black"},
    batchflow_label: {"color": "#FFA500"},
    optimal_label: {"color": "white", "edgecolor": "#0D3104", "hatch": "//"},
}

# Data (batches/sec)
results = {
    "MobNV3": {
        pytorch_label: 5.23,
        coordl_label: 5.47,
        batchflow_label: 11.17,
        optimal_label: 26.41,
    },
    "RN18": {
        pytorch_label: 5.15,
        coordl_label: 5.56,
        batchflow_label: 10.41,
        optimal_label: 25.19,
    },
    "RN50": {
        pytorch_label: 4.88,
        coordl_label: 5.50,
        batchflow_label: 7.75,
        optimal_label: 11.31,
    },
    "VGG16": {
        pytorch_label: 4.48,
        coordl_label: 5.21,
        batchflow_label: 6.01,
        optimal_label: 6.58,
    },
    "ShufNV2": {
        pytorch_label: 5.20,
        coordl_label: 5.65,
        batchflow_label: 9.68,
        # optimal_label: 25.52,
        optimal_label: 8.137,
    },
}

# --- Constants ---
num_batches_per_epoch = 8565
aws_price_per_hour = 12.24   # p3.8xlarge us-west-2 on-demand
seconds_per_hour = 3600

# --- Derived metrics ---
models = list(results.keys())
systems = [pytorch_label, coordl_label, batchflow_label, optimal_label]  # include Ideal as bar

throughput = {system: [results[m][system] for m in models] for system in systems}
time_per_epoch = {system: [num_batches_per_epoch / results[m][system] for m in models] for system in systems}
cost_per_epoch = {system: [t / seconds_per_hour * aws_price_per_hour for t in time_per_epoch[system]] for system in systems}

x = np.arange(len(models))
width = 0.2

# --- Figure 1: Throughput ---
fig, ax = plt.subplots(figsize=(7, 4))
for i, system in enumerate(systems):
    ax.bar(
        x + (i - len(systems)/2) * width + width/2,
        throughput[system],
        width=width,
        label=system,
        color=visual_map_plot[system].get("color", None),
        edgecolor=visual_map_plot[system].get("edgecolor", "black"),
        hatch=visual_map_plot[system].get("hatch", None),
        linewidth=1.5,
    )
ax.set_ylabel("Throughput (batches/sec)")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(loc="upper center", ncol=4)
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_ylim(0, max(max(throughput[s]) for s in systems) * 1.2)
ax.set_axisbelow(True)
fig.tight_layout()
plt.savefig("figures/evaluation/hpo_throughput.pdf", bbox_inches='tight', dpi=300)

# --- Figure 2: Cost ---
fig, ax = plt.subplots(figsize=(7, 4))
for i, system in enumerate(systems):
    ax.bar(
        x + (i - len(systems)/2) * width + width/2,
        cost_per_epoch[system],
        width=width,
        label=system,
        color=visual_map_plot[system].get("color", None),
        edgecolor=visual_map_plot[system].get("edgecolor", "black"),
        hatch=visual_map_plot[system].get("hatch", None),
        linewidth=1.5,
    )
ax.set_ylabel("Cost per epoch (USD)")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(loc="upper center", ncol=4)
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_axisbelow(True)
ax.set_ylim(0, max(max(cost_per_epoch[s]) for s in systems) * 1.2)

fig.tight_layout()
plt.savefig("figures/evaluation/hpo_cost.pdf", bbox_inches='tight', dpi=300)

plt.show()
