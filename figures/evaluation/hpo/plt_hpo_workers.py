import matplotlib.pyplot as plt
import numpy as np
import matplotlib
from data import hpo_results

pytorch_label = "PyTorch Dataloader"
coordl_label = "CoordL"
batchflow_label = "BatchFlow"
tensorsocket_label = "TensorSocket"
optimal_label = "Ideal"

mobilenet_label = "MobileNetV3"
resnet18_label = "ResNet18"
resnet50_label = "ResNet50"
shufflenet_label = "ShuffleNetV2"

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

# Extract models and loader types
models = list(hpo_results.keys())
loaders = [pytorch_label, coordl_label, tensorsocket_label, batchflow_label, optimal_label]

# Build a matrix of throughputs
throughput_data = np.array([
    [hpo_results[m]["Throughput"][loader] for loader in loaders] for m in models
])

# Plot
x = np.arange(len(models))
width = 0.15  # width of each bar

fig, ax = plt.subplots(figsize=(10, 6))

for i, loader in enumerate(loaders):
    ax.bar(x + i * width, throughput_data[:, i], width, label=loader)

# Formatting
ax.set_xlabel("Model")
ax.set_ylabel("Throughput (samples/sec)")
ax.set_title("Model Throughput by Data Loading Framework")
ax.set_xticks(x + width * (len(loaders) - 1) / 2)
ax.set_xticklabels(models)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()