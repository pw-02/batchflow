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
pytorch_label = "PyTorch"
batchflow_label = "BatchFlow"
optimal_label = "Ideal"
batchflow_prefetch_label = "BatchFlow (prefetch)"

# Visual map
visual_map_plot = {
    coordl_label: {"color": "#A3B6CE"},
    pytorch_label: {"color": "black"},
    batchflow_label: {"color": "#FFA500"},
    optimal_label: {"color": "#0D3104", "linestyle": "--" },
}

# Data (batches/sec)
# Data (batches/sec) with shortened model names
results = {
    "MobNV3": {   # MobileNetV3
        pytorch_label: 5.22950617633674,
        coordl_label: 5.47057341,
        batchflow_label: 11.1675531469462,
        batchflow_prefetch_label: 221.5514226580045,
        optimal_label: 26.4090197059718,
    },
    "RN18": {     # ResNet18
        pytorch_label: 5.1498374071064,
        coordl_label: 5.564041477,
        batchflow_label: 10.41296778,
        batchflow_prefetch_label: 0,
        optimal_label: 25.1886380190516,
    },
    "RN50": {     # ResNet50
        pytorch_label: 4.881022409,
        coordl_label: 5.50445282792234,
        batchflow_label: 7.747311552,
        batchflow_prefetch_label: 0,
        optimal_label: 11.3112652681111,
    },
    "VGG16": {   # VGG16 (already short enough)
        pytorch_label: 4.480476243,
        coordl_label: 5.20779006302233,
        batchflow_label: 6.008905707,
        batchflow_prefetch_label: 0,
        optimal_label: 6.58319302538718,
    },
    "ShufNV2": {  # ShuffleNetV2
        pytorch_label: 5.20210089779218,
        coordl_label: 5.64693878717824,
        batchflow_label: 9.678306899,
        batchflow_prefetch_label: 0,
        optimal_label: 25.5160864759889,
    },
}


# --- Constants ---
num_batches_per_epoch = 8565
aws_price_per_hour = 12.24   # p3.8xlarge us-west-2 on-demand
seconds_per_hour = 3600

# --- Derived metrics ---
models = list(results.keys())
systems = [pytorch_label, coordl_label, batchflow_label]

throughput = {system: [results[m][system] for m in models] for system in systems}

time_per_epoch = {
    system: [num_batches_per_epoch / results[m][system] for m in models]
    for system in systems
}
cost_per_epoch = {
    system: [t / seconds_per_hour * aws_price_per_hour for t in time_per_epoch[system]]
    for system in systems
}

x = np.arange(len(models))
width = 0.27

# --- Figure 1: Throughput ---
fig, ax = plt.subplots(figsize=(7, 4))
for i, system in enumerate(systems):
    ax.bar(
        x + i*width - width,
        throughput[system],
        width=width,
        label=system,
        color=visual_map_plot[system]["color"],
        edgecolor="black",
        linewidth=1.5,
    )
ax.set_ylabel("Throughput (batches/sec)")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(loc="upper center", ncol=3)
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_ylim(0, max(max(throughput[system]) for system in systems) * 1.2)
ax.set_axisbelow(True)
fig.tight_layout()
plt.savefig("figures/evaluation/hpo_throughput.pdf", bbox_inches='tight', dpi=300)

# --- Figure 2: Cost ---
fig, ax = plt.subplots(figsize=(7, 4))
for i, system in enumerate(systems):
    ax.bar(
        x + i*width - width,
        cost_per_epoch[system],
        width=width,
        label=system,
        color=visual_map_plot[system]["color"],
        edgecolor="black",
        linewidth=1.5,
    )
ax.set_ylabel("Cost per epoch (USD)")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(loc="upper center", ncol=3)
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_axisbelow(True)
ax.set_ylim(0, max(max(cost_per_epoch[system]) for system in systems) * 1.2)

fig.tight_layout()
plt.savefig("figures/evaluation/hpo_cost.pdf", bbox_inches='tight', dpi=300)

plt.show()
