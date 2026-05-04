import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 13,
    "font.size": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 1.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

workers = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52]

pytorch = [12, 22, 35, 50, 60, 60, 60]
batchflow = [3.08, 10.77, 15.25, 18.25, 21.21, 24.57, 25.96, 28.13, 29.64, 31.02, 32.99, 34.42, 35.15]
peak = 36.64

batchflow_label = "BatchFlow"

# Use consistent, print-friendly styling
line_color = "#127A7A"
ideal_color = "#000000"

fig, ax = plt.subplots(figsize=(3.3, 2.8))

# Main curve (markers help readability in small figures / grayscale)
ax.plot(
    workers,
    batchflow,
    label=batchflow_label,
    linewidth=2.2,
    marker="o",
    markersize=4.5,
    markeredgewidth=0.0,
    color=line_color,
)

# Ideal line
ax.axhline(
    peak,
    linestyle="--",
    linewidth=2.0,
    color=ideal_color,
    label="Ideal (compute-bound)",
)

# Axes labels (fix typo)
ax.set_xlabel("Number of data workers")
ax.set_ylabel("Throughput (batches/s)")

# Linear axis is clearer here; keep ticks but reduce clutter if needed
ax.set_xticks(workers)
ax.set_xlim(min(workers) - 1, max(workers) + 1)

# Make y-limits a bit padded
ymax = max(max(batchflow), peak)
ax.set_ylim(0, ymax * 1.08)

# Subtle grid + clean spines
ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.55)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(frameon=True, loc="lower right")

fig.tight_layout(pad=0.2)
fig.savefig("worker_scaling_throughput_abs.pdf", bbox_inches="tight")
plt.show()
plt.close(fig)
