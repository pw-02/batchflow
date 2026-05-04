import matplotlib.pyplot as plt
import numpy as np
from data import workloads

# --- Custom system appearance map (same colors as throughput plot) ---
coordl_label = "CoorDL"
tensorsocket_label = "TensorSocket"
batchflow_label = "BatchFlow"
pytorch_label = "PyTorch"
ideal_label = "Ideal"

# visual_map_plot = {
#     coordl_label: {"color": "#A3B6CE", "hatch": ""},
#     tensorsocket_label: {"color": "#EB9B07", "hatch": ""},
#     batchflow_label: {"color": "#127A7A", "hatch": ""},
#     ideal_label: {"color": "#555555", "hatch": ""},
#     pytorch_label: {"color": "#e0e1e1", "hatch": ""},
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
# --- Hatching map for time breakdown components ---
component_hatch = {
    "io_stalls_pct": {"hatch": "//", "label": "I/O"},
    "prep_stall_pct": {"hatch": "...", "label": "Prep"},
    "gpu_time_pct": {"hatch": "", "label": "Train"},
}

# --- Matplotlib publication style ---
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
    "pdf.fonttype":42,
    "ps.fonttype": 42,
})


# --- Prepare figure ---
workload_ids = sorted(workloads.keys())

#remove ideal from workload systems
for wid in workload_ids:
    if "Ideal" in workloads[wid]["dataloader_systems"]:
        del workloads[wid]["dataloader_systems"]["Ideal"]


fig, axes = plt.subplots(1, 3, figsize=(10.4, 3), sharey=True)

# --- Plot each workload ---
for i, wid in enumerate(workload_ids):
    ax = axes[i]
    wdata = workloads[wid]
    systems = list(wdata["dataloader_systems"].keys())

    # Extract time breakdowns (%)
    io_vals = [wdata["dataloader_systems"][s]["aggregate_metrics"]["io_stalls_pct"] * 100 for s in systems]
    prep_vals = [wdata["dataloader_systems"][s]["aggregate_metrics"]["prep_stall_pct"] * 100 for s in systems]
    gpu_vals = [wdata["dataloader_systems"][s]["aggregate_metrics"]["gpu_time_pct"] * 100 for s in systems]

    x = np.arange(len(systems))
    bar_width = 0.60

    # Stacked bars (colored by system, hatched by component)
    for xi, sys in zip(x, systems):
        base = 0
        for comp, vals in zip(
            ["io_stalls_pct", "prep_stall_pct", "gpu_time_pct"],
            [io_vals, prep_vals, gpu_vals]
        ):
            hatch = component_hatch[comp]["hatch"]
            color = visual_map_plot.get(sys, {"color": "#999999"})["color"]
            ax.bar(
                xi, vals[systems.index(sys)],
                bottom=base,
                color=color,
                hatch=hatch,
                edgecolor="black",
                linewidth=2.0,
                width=bar_width,
            )
            base += vals[systems.index(sys)]

    # --- Axis formatting ---
    ax.set_xticks([np.mean(x)])
    ax.set_xticklabels([wdata["task"]], ha="center")
    if i == 0:
        ax.set_ylabel("Time Breakdown (%)", labelpad=4)
    ax.set_ylim(0, 130)
    #remove all y ticks that are above 100
    ax.set_yticks([0, 25, 50, 75, 100])
    # ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)

    legend_handles = [
        plt.Rectangle(
            (0, 0), 1, 1,
            facecolor="#ffffff",  # neutral fill
            hatch=component_hatch[k]["hatch"],
            edgecolor="black",
            linewidth=1.4,
        )
        for k in component_hatch
    ]
    legend_labels = [v["label"] for v in component_hatch.values()]
    ax.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        frameon=True,
        handlelength=1.5,
        ncol=len(legend_labels),
        fontsize=10,
        edgecolor="#3C3B3B",
    )

# --- Layout and save ---
plt.tight_layout(rect=[0, 0, 1, 0.97])
# plt.subplots_adjust(top=0.9, wspace=0.25, left=0.08, right=0.98)
plt.savefig("fig_time_breakdown.pdf", bbox_inches="tight", pad_inches=0.03)
plt.show()
