import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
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

# --- Hatching map for components ---
component_hatch = {
    "io_stalls_pct": {"hatch": "//", "label": "I/O"},
    "prep_stall_pct": {"hatch": "...", "label": "Prep"},
    "gpu_time_pct": {"hatch": "", "label": "Train"},
}

# --- Matplotlib style for publication ---
plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.linewidth": 1.0,
    "legend.fontsize": 6,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# --- Prepare figure ---
workload_ids = sorted(workloads.keys())
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.85), sharey=True)

# Avoid mutating original workloads and remove Ideal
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

# --- Component legend handles ---
component_handles = [
    Patch(
        facecolor="white",
        edgecolor="black",
        linewidth=0.6,
        hatch=component_hatch[comp]["hatch"],
        label=component_hatch[comp]["label"],
    )
    for comp in component_hatch
]

# --- Plot each workload ---
for i, wid in enumerate(workload_ids):
    ax = axes[i]
    wdata = filtered_workloads[wid]
    systems = list(wdata["dataloader_systems"].keys())

    # Extract breakdowns
    io_vals = [
        wdata["dataloader_systems"][s]["aggregate_metrics"]["io_stalls_pct"] * 100
        for s in systems
    ]
    prep_vals = [
        wdata["dataloader_systems"][s]["aggregate_metrics"]["prep_stall_pct"] * 100
        for s in systems
    ]
    gpu_vals = [
        wdata["dataloader_systems"][s]["aggregate_metrics"]["gpu_time_pct"] * 100
        for s in systems
    ]

    x = np.arange(len(systems))
    bar_width = 0.58

    # Stacked bars
    for xi, sys, io, prep, gpu in zip(x, systems, io_vals, prep_vals, gpu_vals):
        color = visual_map_plot.get(sys, {"color": "#999999"})["color"]

        base = 0
        for val, comp in zip(
            [io, prep, gpu],
            ["io_stalls_pct", "prep_stall_pct", "gpu_time_pct"]
        ):
            ax.bar(
                xi,
                val,
                bottom=base,
                color=color,
                hatch=component_hatch[comp]["hatch"],
                edgecolor="black",
                linewidth=1.0,
                width=bar_width,
                zorder=3,
            )
            base += val

    # Axis formatting
    ax.set_xticks([np.mean(x)])
    ax.set_xticklabels([wdata["task"]], ha="center")

    if i == 0:
        ax.set_ylabel("Time Breakdown (%)", labelpad=2)

    ax.set_ylim(0, 130)
    ax.set_yticks([0, 25, 50, 75, 100])

    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)

    # Clean axes
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Per-subplot component legend only ---
    ax.legend(
    handles=component_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.995),
    frameon=False,
    fancybox=False,
    framealpha=1.0,
    # edgecolor="#3C3B3B",
    fontsize=7.3,
    ncol=3,
    handlelength=1.95,
    handleheight=0.85,
    handletextpad=0.32,
    borderpad=0.24,
    labelspacing=0.20,
    columnspacing=0.55,
)

# --- Layout and save ---
plt.tight_layout(rect=[0, 0, 1, 1])
plt.savefig("fig_time_breakdown_test.pdf", bbox_inches="tight", pad_inches=0.02)
plt.show()