from data import ablation_results as workloads
import matplotlib.pyplot as plt
import numpy as np
import csv

# --- Custom style mapping ---
visual_map_plot = {
    "Baseline": {"color": "#e0e1e1", "hatch": ""},
    "+ Disaggregation": {"color": "#A3B6CE", "hatch": ""},
    "+ Coordination": {"color": "#EB9B07", "hatch": ""},
    "+ Caching (full)": {"color": "#127A7A", "hatch": ""},
}

plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times New Roman", "Times"],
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
fig, axes = plt.subplots(1, len(workload_ids), figsize=(8, 2.25), sharey=True)

# If there is only 1 workload, axes is not a list; normalize to list for indexing.
if len(workload_ids) == 1:
    axes = [axes]

bar_width = 0.5

# --- Collect raw data for saving ---
raw_rows = []  # each row: workload_id, task, ablation, throughput, speedup_vs_baseline

# --- Plot each workload as a panel ---
for i, wid in enumerate(workload_ids):
    ax = axes[i]
    wdata = workloads[wid]
    task = wdata.get("task", str(wid))

    ablations = list(wdata["ablation_results"].keys())
    throughputs = [
        wdata["ablation_results"][a]["aggregate_metrics"]["throughput"] for a in ablations
    ]

    baseline_thr = throughputs[0]  # assuming first is "Baseline"
    x = np.arange(len(ablations))

    # Save raw rows (include speedup vs baseline)
    for ab, thr in zip(ablations, throughputs):
        speedup = (thr / baseline_thr) if baseline_thr else float("nan")
        raw_rows.append([wid, task, ab, thr, speedup])

    # Bar chart with custom colors
    for xi, (ab, thr) in enumerate(zip(ablations, throughputs)):
        props = visual_map_plot.get(ab, {"color": "#999999", "hatch": ""})
        ax.bar(
            xi,
            thr,
            color=props["color"],
            hatch=props["hatch"],
            edgecolor="black",
            linewidth=1.5,
            width=bar_width,
            zorder=3,
        )

    # Axis formatting
    ax.set_xticks([np.mean(x)])
    ax.set_xticklabels([task], ha="center")
    if i == 0:
        ax.set_ylabel("Throughput (batches/s)")
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

# --- Shared legend ---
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

fig.legend(
    handles, labels,
    loc="upper center",
    ncol=len(labels),
    frameon=True,
    bbox_to_anchor=(0.5, 1.12)
)

# --- Layout + save plot ---
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("fig_ablation_throughput1.pdf", bbox_inches="tight", pad_inches=0.03)
plt.show()

# --- Save raw data to CSV ---
with open("raw_ablation_throughput.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["workload_id", "task", "ablation", "throughput_batches_per_s", "speedup_vs_baseline"])
    writer.writerows(raw_rows)

print("Saved raw ablation data to raw_ablation_throughput.csv")
