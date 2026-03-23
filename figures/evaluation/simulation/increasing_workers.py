import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 13,
    "font.size": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 1.75,
    "xtick.direction": "in",
    "ytick.direction": "in",
})
workers = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52]

# example data
# pytorch = [12, 22, 35, 50, 60, 60, 60]
# coordl = [15, 30, 45, 58, 65, 65, 65]
# tensorsocket = [18, 35, 55, 70, 75, 75, 75]
batchflow = [3.08, 10.77, 15.25, 18.25, 21.21, 24.57, 25.96, 28.13, 29.64, 31.02, 32.99, 34.42, 35.15]

peak = 36.64

coordl_label = "CoordDL"
tensorsocket_label = "TensorSocket"
batchflow_label = "BatchFlow"
ideal_label = "Ideal"
pytorch_label = "PyTorch"

visual_map_plot = {
    coordl_label:       {"color": "#0E2B4E", "hatch": ""},
    tensorsocket_label: {"color": "#A06C0B", "hatch": ""},
    batchflow_label:    {"color": "#127A7A", "hatch": ""},
    ideal_label:        {"color": "#4C0202", "hatch": ""},
    pytorch_label:      {"color": "#1B4F62", "hatch": ""},
}

colors = {
    "PyTorch":      "#000000",
    "CoordDL":      "#5A5A5A",
    "TensorSocket": "#9A9A9A",
    "BatchFlow":    "#1F77B4",  # muted blue
    "Ideal":        "#000000",
}


plt.figure(figsize=(3.3, 2.8))

# plt.plot(workers, pytorch, label=pytorch_label)
# plt.plot(workers, coordl, label=coordl_label)
# plt.plot(workers, tensorsocket, label=tensorsocket_label)
plt.plot(workers, batchflow, linewidth=2.0, label=batchflow_label)

# plt.axhline(peak, linestyle='--', linewidth=2.2, color='black')
plt.axhline(
    peak,
    linestyle="--",
    linewidth=2.6,
    color=colors["Ideal"],
    # alpha=0.7,
    label="Ideal",
)

plt.xscale('log', base=2)
plt.gca().xaxis.set_major_formatter(ScalarFormatter())
plt.xticks(workers)

plt.xlabel('Number of data workers')
plt.ylabel('Throughput (batches/c)')

plt.legend(frameon=True, loc='lower right')
plt.gca().grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6)

plt.tight_layout(pad=0.2)
plt.savefig('worker_scaling_throughput_abs.pdf', bbox_inches='tight')
plt.show()
plt.close()
