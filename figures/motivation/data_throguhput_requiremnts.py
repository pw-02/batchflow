import matplotlib.pyplot as plt
import numpy as np

# --- Figure Aesthetics for Publication ---
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    # "figure.dpi": 300,
    "font.family": "serif",
})

# --- Example Models and GPUs ---
models = ["ResNet-50", "MobileNetV2", "EfficientNet-B0", "ViT-B"]
gpus = ["V100", "RTX-4090"]   # your three GPUs

# --- Replace with your real measurements (samples/sec) ---
throughput = {
    "V100": [450, 320, 380, 500],
    "RTX-4090":[5.57, 12.37, 9.54, 2.27],
}

#multiply throughput values by batch size to get samples/sec
batch_size = 128
for gpu in gpus:
    throughput[gpu] = [x * batch_size for x in throughput[gpu]]

# --- Plotting ---
x = np.arange(len(models))
width = 0.22   # narrower to fit 3 bars per group

fig, ax = plt.subplots(figsize=(6, 3))

# Colors chosen to be grayscale-friendly + distinguishable
colors = ["#4c72b0", "#55a868", "#c44e52"]

for i, gpu in enumerate(gpus):
    ax.bar(x + (i - 1)*width, throughput[gpu], width,
           label=gpu, color=colors[i])

# --- Labels and Styling ---
ax.set_ylabel("Samples/sec")
ax.set_xlabel("Model Architecture")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=0)
ax.legend(frameon=True)

# Cleaner axes
# ax.spines["top"].set_visible(False)
# ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()
