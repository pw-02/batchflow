
from data import ablation_results as workloads
import matplotlib.pyplot as plt
import numpy as np
# --- Custom style mapping (like your visual_map_plot) ---
visual_map_plot = {
    "Baseline": {"color": "#e0e1e1", "hatch": ""},
    "+ Disaggregation": {"color": "#A3B6CE", "hatch": ""},
    "+ Coordination": {"color": "#EB9B07", "hatch": ""},
    "+ Caching (full)": {"color": "#127A7A", "hatch": ""},
}
# visual_map_plot = {
#     "Baseline": {"color": "#e0e1e1", "hatch": ""},
#     "+ Disaggregation": {"color": "#b5c7d3", "hatch": ""},
#     "+ Coordination": {"color": "#7a9eb2", "hatch": ""},
#     "+ Caching (full)": {"color": "#2f667c", "hatch": ""},
# }

plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.linewidth": 1.2,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# --- Prepare figure ---
workload_ids = sorted(workloads.keys())
fig, axes = plt.subplots(1, len(workload_ids), figsize=(8, 2), sharey=True)

bar_width = 0.5

# --- Plot each workload as a panel ---
for i, wid in enumerate(workload_ids):
    ax = axes[i]
    wdata = workloads[wid]
    ablations = list(wdata["ablation_results"].keys())
    throughputs = [
        wdata["ablation_results"][a]["aggregate_metrics"]["throughput"] for a in ablations
    ]

    baseline = throughputs[0]  # assuming first is "Baseline"
    x = np.arange(len(ablations))

    # Bar chart with custom colors
    for xi, (ab, thr) in enumerate(zip(ablations, throughputs)):
        props = visual_map_plot.get(ab, {"color": "#999999", "hatch": ""})
        bar = ax.bar(
            xi,
            thr,
            color=props["color"],
            hatch=props["hatch"],
            edgecolor="black",
            linewidth=1.5,
            width=bar_width,
            zorder=3,
        )

        # --- Annotate speedup ---
        # if ab != "Baseline":
        #     speedup = thr / baseline
        #     ax.text(
        #         xi, thr + 0.2,              # slightly above bar
        #         f"×{speedup:.2f}",          # or f"+{(speedup-1)*100:.0f}%" for percent
        #         ha="center", va="bottom",
        #         fontsize=10, fontweight="semibold"
        #     )

    # Axis formatting
    ax.set_xticks([np.mean(x)])
    ax.set_xticklabels([wdata["task"]], ha="center")
    if i == 0:
        ax.set_ylabel("Throughput (batches/s)")
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

# --- Shared legend (Baseline / +Disaggregation / +Caching) ---
handles, labels = [], []
for ab, style in visual_map_plot.items():
    patch = plt.Rectangle(
        (0, 0), 1, 1,
        facecolor=style["color"],
        hatch=style["hatch"],
        edgecolor="black",
        linewidth=0.6,
    )
    handles.append(patch)
    labels.append(ab)

#     axes[i].legend(
#         handles, labels,
#         loc="upper center",
#         # ncol=len(labels),
#         # frameon=True,
#         # bbox_to_anchor=(0.5, 1.12)
#     )

fig.legend(
    handles, labels,
    loc="upper center",
    ncol=len(labels),
    frameon=True,
    bbox_to_anchor=(0.5, 1.12)
)

# --- Layout ---
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("fig_ablation_throughput.pdf", bbox_inches="tight", pad_inches=0.03)
plt.show()