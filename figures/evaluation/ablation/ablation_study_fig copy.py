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

# Short display labels for a cleaner legend
legend_label_map = {
    "Baseline": "Colocated-Static",
    "+ Disaggregation": "+ Disaggregation",
    "+ Coordination": "+ Coordination",
    "+ Caching (full)": "+ Caching",
}

# --- Matplotlib style for a short full-width paper figure ---
plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.linewidth": 1.0,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# --- Prepare figure ---
workload_ids = sorted(workloads.keys())
fig, axes = plt.subplots(1, len(workload_ids), figsize=(6.8, 1.9), sharey=True)

if len(workload_ids) == 1:
    axes = [axes]

bar_width = 0.56

# --- Collect raw data for saving ---
raw_rows = []

# --- Plot each workload as a panel ---
for i, wid in enumerate(workload_ids):
    ax = axes[i]
    wdata = workloads[wid]
    task = wdata.get("task", str(wid))

    ablations = list(wdata["ablation_results"].keys())
    throughputs = [
        wdata["ablation_results"][a]["aggregate_metrics"]["throughput"]
        for a in ablations
    ]

    baseline_thr = throughputs[0] if throughputs else 0
    x = np.arange(len(ablations))

    # Save raw rows
    for ab, thr in zip(ablations, throughputs):
        speedup = (thr / baseline_thr) if baseline_thr else float("nan")
        raw_rows.append([wid, task, ab, thr, speedup])

    # Bars
    for xi, ab, thr in zip(x, ablations, throughputs):
        props = visual_map_plot.get(ab, {"color": "#999999", "hatch": ""})
        ax.bar(
            xi,
            thr,
            color=props["color"],
            hatch=props["hatch"],
            edgecolor="black",
            linewidth=1.0,
            width=bar_width,
            zorder=3,
        )

    # Axis formatting
    ax.set_xticks([np.mean(x)])
    ax.set_xticklabels([task], ha="center")

    if i == 0:
        ax.set_ylabel("Throughput\n(batches/s)", labelpad=2)

    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# --- Shared legend ---
handles, labels = [], []
for ab, style in visual_map_plot.items():
    patch = plt.Rectangle(
        (0, 0), 1, 1,
        facecolor=style["color"],
        hatch=style["hatch"],
        edgecolor="black",
        linewidth=0.8,
    )
    handles.append(patch)
    labels.append(legend_label_map.get(ab, ab))

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=True,
    bbox_to_anchor=(0.5, 1.12),
    columnspacing=0.9,
    handletextpad=0.4,
    borderpad=0.3,
)

# --- Layout + save plot ---
plt.tight_layout(rect=[0, 0, 1, 0.88])
plt.savefig("fig_ablation_throughput1.pdf", bbox_inches="tight", pad_inches=0.01)
plt.show()

# --- Save raw data to CSV ---
with open("raw_ablation_throughput.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "workload_id",
        "task",
        "ablation",
        "throughput_batches_per_s",
        "speedup_vs_baseline",
    ])
    writer.writerows(raw_rows)

print("Saved raw ablation data to raw_ablation_throughput.csv")