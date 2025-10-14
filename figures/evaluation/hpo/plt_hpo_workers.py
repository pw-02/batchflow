import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# --- Typography / style ---
matplotlib.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 11,
    "font.size": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 1,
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
    coordl_label: {"color": "#A3B6CE", "hatch": ""},
    tensorsocket_label: {"color": "#EB9B07", "hatch": ""},
    batchflow_label: {"color": "#127A7A", "hatch": ""},
    ideal_label: {"color": "#555555", "hatch": ""},
    pytorch_label: {"color": "#e0e1e1", "hatch": ""},
    # tfdata_label: {"color": "#91cf60", "hatch": ""},
}
# Data
results = {
    "MobNV3": {"Throughput": {
        pytorch_label: 5.866762283,
        coordl_label: 8.674217882,
        batchflow_label: 29.52903939,
        optimal_label: 29.5090197059718,
    }},
    "RN18": {"Throughput": {
        pytorch_label: 5.882838473,
        coordl_label: 9.111463893,
        batchflow_label: 29.55293648,
        optimal_label: 29.886380190516,
    }},
    "RN50": {"Throughput": {
        pytorch_label: 5.765160491,
        coordl_label: 9.16005427,
        batchflow_label: 11.31041034,
        optimal_label: 11.3412652681111,
    }},
    "ShufNV2": {"Throughput": {
        pytorch_label: 5.909713327,
        coordl_label: 9.860837808,
        batchflow_label: 27.4404514403475,
        optimal_label: 27.5160864759889,
    }},
}
# --- Constants ---
num_batches_per_epoch = 8565
aws_price_per_hour = 12.24   # p3.8xlarge us-west-2 on-demand
seconds_per_hour = 3600

# --- Extract metrics ---
models = list(results.keys())
systems = [pytorch_label, coordl_label, batchflow_label, optimal_label]

throughput = {
    system: [results[m]["Throughput"][system] for m in models]
    for system in systems
}

time_per_epoch = {
    system: [num_batches_per_epoch / results[m]["Throughput"][system] for m in models]
    for system in systems
}

cost_per_epoch = {
    system: [t / seconds_per_hour * aws_price_per_hour for t in time_per_epoch[system]]
    for system in systems
}

# --- Figure 1: Throughput ---
x = np.arange(len(models))
width = 0.2

fig, ax = plt.subplots(figsize=(4.25, 2.3))  # ~50% width figure
for i, system in enumerate(systems):
    ax.bar(
        x + (i - len(systems)/2) * width + width/2,
        throughput[system],
        width=width,
        label=system,
        color=visual_map_plot[system].get("color", None),
        edgecolor="black",
        hatch=visual_map_plot[system].get("hatch", None),
        linewidth=0.8,
    )

ax.set_ylabel("Throughput (batches/sec)")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=30, ha="right")
ax.legend(loc="upper center", fontsize=9, ncol=3, frameon=True, framealpha=0.8)
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_ylim(0, max(max(throughput[s]) for s in systems) * 1.6)
ax.set_axisbelow(True)

fig.tight_layout(pad=0.3)
plt.savefig("figures/evaluation/throughput_half.pdf", bbox_inches="tight", dpi=300, transparent=True)
plt.show()

# --- Figure 2: Cost per epoch ---
systems_no_ideal = [pytorch_label, coordl_label, batchflow_label]
bar_width = 0.26

fig, ax = plt.subplots(figsize=(4.25, 2.3))  # ~50% width figure
for i, system in enumerate(systems_no_ideal):
    ax.bar(
        x + (i - len(systems_no_ideal)/2) * bar_width + bar_width/2,
        cost_per_epoch[system],
        width=bar_width,
        label=system,
        color=visual_map_plot[system].get("color", None),
        edgecolor="black",
        hatch=visual_map_plot[system].get("hatch", None),
        linewidth=0.8,
    )

ax.set_ylabel("Cost/epoch ($)")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=30, ha="right")
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_ylim(0, max(max(cost_per_epoch[s]) for s in systems_no_ideal) * 1.3)
ax.set_axisbelow(True)
ax.legend(loc="upper center", fontsize=9, ncol=3, frameon=True, framealpha=0.8)

fig.tight_layout(pad=0.3)
plt.savefig("figures/evaluation/cost_half.pdf", bbox_inches="tight", dpi=300, transparent=True)
plt.show()