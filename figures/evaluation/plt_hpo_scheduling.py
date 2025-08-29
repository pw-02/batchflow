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
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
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
    pytorch_label: {"color": "black"},
    batchflow_label: {"color": "#EB9B07", "hatch": ".."},
    optimal_label: {"color": "#185508", "hatch": "//"},
}

# Data (batches/sec) – nested structure
results = {
    "MobNV3": {
        "Throughput": {
            pytorch_label: 5.866762283,
            coordl_label: 8.674217882,
            batchflow_label: 14.1888142651294,
            optimal_label: 16.827,
        },
        "Cache Hit Ratio": {
            pytorch_label: 0.1,
            coordl_label: 0.75,
            batchflow_label: 0.75,
            optimal_label: 0.75,
        },
        "CPU Utilization": {
            pytorch_label: 0.87,
            coordl_label: 0.39,
            batchflow_label: 0.72,
            optimal_label: 0,
        }
    },
    "RN18": {
        "Throughput": {
            pytorch_label: 5.882838473,
            coordl_label: 9.111463893,
            batchflow_label: 0.73,
            optimal_label: 16.902,
        },
        "Cache Hit Ratio": {
            pytorch_label: 0.1,
            coordl_label: 0.75,
            batchflow_label: 0.75,
            optimal_label: 0.75,
        },
        "CPU Utilization": {
            pytorch_label: 0.88,
            coordl_label: 0.43,
            batchflow_label: 0.74,
            optimal_label: 0,
        }
    },
    "RN50": {
        "Throughput": {
            pytorch_label: 5.765160491,
            coordl_label: 9.16005427,
            batchflow_label: 10.09353879,
            optimal_label: 11.425,
        },
        "CPU Utilization": {
            pytorch_label: 0.89,
            coordl_label: 0.53,
            batchflow_label: 0.42,
            optimal_label: 0,
        },
        "Cache Hit Ratio": {
            pytorch_label: 0.1,
            coordl_label: 0.75,
            batchflow_label: 0.75,
            optimal_label: 0.75,
        }
    },
    "VGG16": {
        "Throughput": {
            pytorch_label: 5.639837125,
            coordl_label: 6.519983399,
            batchflow_label: 6.50947277,
            optimal_label: 6.652,
        },
        "Cache Hit Ratio": {
            pytorch_label: 0.1,
            coordl_label: 0.75,
            batchflow_label: 0.75,
            optimal_label: 0.75,
        },
        "CPU Utilization": {
            pytorch_label: 0.88,
            coordl_label: 0.41,
            batchflow_label: 0.43,
            optimal_label: 0,
        }
    },
    "ShufNV2": {
        "Throughput": {
            pytorch_label: 5.909713327,
            coordl_label: 9.860837808,
            batchflow_label: 13.88381059,
            optimal_label: 16.827,
        },
        "Cache Hit Ratio": {
            pytorch_label: 0.1,
            coordl_label: 0.75,
            batchflow_label: 0.75,
            optimal_label: 0.75,
        },
        "CPU Utilization": {
            pytorch_label: 0.89,
            coordl_label: 0.48,
            batchflow_label: 0.73,
            optimal_label: 0,
        }
    },
}

# --- Constants ---
num_batches_per_epoch = 8565
aws_price_per_hour = 12.24   # p3.8xlarge us-west-2 on-demand
seconds_per_hour = 3600

# --- Derived metrics ---
models = list(results.keys())
systems = [pytorch_label, coordl_label, batchflow_label, optimal_label]  # include Ideal


# Extract throughput correctly from nested structure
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

# --- Derived metrics for cache hit ratio ---
cache_hit_ratio = {
    system: [results[m]["Cache Hit Ratio"][system] for m in models]
    for system in systems
}
# --- Derived metrics for CPU utilization ---
cpu_utilization = {
    system: [results[m]["CPU Utilization"][system] for m in models]
    for system in systems
}


x = np.arange(len(models))
width = 0.18

# --- Figure: Throughput ---
fig, ax = plt.subplots(figsize=(8.5, 2.1))
for i, system in enumerate(systems):
    ax.bar(
        x + (i - len(systems)/2) * width + width/2,
        throughput[system],
        width=width,
        label=system,
        color=visual_map_plot[system].get("color", None),
        edgecolor=visual_map_plot[system].get("edgecolor", "black"),
        hatch=visual_map_plot[system].get("hatch", None),
        linewidth=1.2,
    )

ax.set_ylabel("Throughput (batches/sec)")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(loc="upper center", ncol=4)
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_ylim(0, max(max(throughput[s]) for s in systems) * 1.4)
ax.set_axisbelow(True)

fig.tight_layout()
plt.savefig("figures/evaluation/hpo_throughput.pdf", bbox_inches="tight", dpi=300, transparent=True)
plt.show()

# --- Figure 2: Cost per epoch (1/3 width, no Ideal, with thicker bars) ---
systems_no_ideal = [pytorch_label, coordl_label, batchflow_label]

fig, ax = plt.subplots(figsize=(2.3, 1.78))  # small figure

# Wider bars for visibility
bar_width = 0.26  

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

ax.set_ylabel("Cost/epoch ($)", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)

# Legend is optional in small plots — comment out if cramped
# ax.legend(loc="upper center", ncol=3, fontsize=7, frameon=False)

ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_ylim(0, max(max(cost_per_epoch[s]) for s in systems_no_ideal) * 1.3)
ax.set_axisbelow(True)

fig.tight_layout(pad=0.3)
plt.savefig("figures/evaluation/hpo_cost.pdf", bbox_inches="tight", dpi=300, transparent=True)


# --- Figure 3: Cache Hit Ratio (1/3 width, no Ideal) ---
systems_no_ideal = [pytorch_label, coordl_label, batchflow_label]

fig, ax = plt.subplots(figsize=(2.3, 1.78))  # small figure

bar_width = 0.30  # thicker bars for visibility

for i, system in enumerate(systems_no_ideal): 
    ax.bar(
        x + (i - len(systems_no_ideal)/2) * bar_width + bar_width/2,
        cache_hit_ratio[system],
        width=bar_width,
        label=system,
        color=visual_map_plot[system].get("color", None),
        edgecolor="black",
        hatch=visual_map_plot[system].get("hatch", None),
        linewidth=0.8,
    )

ax.set_ylabel("Cache Hit %", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)

# Format y-axis as percentage
ax.set_ylim(0, 1.05)
ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels([f"{int(v*100)}" for v in ax.get_yticks()])
# ax.tick_params(axis="y", labelsize=7)

# Optional legend
# ax.legend(loc="upper center", ncol=3, fontsize=7, frameon=False)

ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_axisbelow(True)

fig.tight_layout(pad=0.3)
plt.savefig("figures/evaluation/hpo_cache_hit.pdf", bbox_inches="tight", dpi=300, transparent=True)

# --- Figure 4: CPU Utilization (1/3 width, no Ideal) ---
systems_no_ideal = [pytorch_label, coordl_label, batchflow_label]

fig, ax = plt.subplots(figsize=(2.3, 1.78))  # same small figure size

bar_width = 0.25  # thicker bars for visibility

for i, system in enumerate(systems_no_ideal):
    ax.bar(
        x + (i - len(systems_no_ideal)/2) * bar_width + bar_width/2,
        cpu_utilization[system],
        width=bar_width,
        label=system,
        color=visual_map_plot[system].get("color", None),
        edgecolor="black",
        hatch=visual_map_plot[system].get("hatch", None),
        linewidth=0.8,
    )

ax.set_ylabel("CPU Util (%)", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)

# Format y-axis as percentage
ax.set_ylim(0, 1.05)
ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels([f"{int(v*100)}" for v in ax.get_yticks()])

# Optional legend
# ax.legend(loc="upper center", ncol=3, fontsize=7, frameon=False)

ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.set_axisbelow(True)

fig.tight_layout(pad=0.3)
plt.savefig("figures/evaluation/hpo_cpu_util.pdf", bbox_inches="tight", dpi=300, transparent=True)
plt.show()
