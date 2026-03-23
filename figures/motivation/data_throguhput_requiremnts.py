import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# --- Typography / style ---
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    #bold fonts tend to look better in figures
    "font.weight": "light",
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 9,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
})



# --- Models & GPUs ---
models = ["ResNet-50", "MobileNetV2", "EfficientNet-B0", "ViT-B/16"]
gpus = ["V100", "RTX4090"]

# --- Replace with your REAL measurements ---
# currently these appear to be *batches/sec*
throughput = {
    "V100":     [2.97, 22.72, 10.00, 4.02],
    "RTX4090":  [5.57, 12.37, 9.54, 2.27],
}

batch_size = 128

# Convert batch throughput → samples/sec
for gpu in gpus:
    throughput[gpu] = [x * batch_size for x in throughput[gpu]]

# Convert to k samples/sec for readability
# for gpu in gpus:
#     throughput[gpu] = [x / 1000 for x in throughput[gpu]]


# --- Plotting ---
x = np.arange(len(models))
width = 0.30

fig, ax = plt.subplots(figsize=(4.6, 2.8))   # KEY: single-column width

colors = ["#008080", "#D3D3D3"]  # 2 GPUs, 2 colors

for i, gpu in enumerate(gpus):
    ax.bar(x + i*width - width/2, throughput[gpu], width,
           label=gpu, color=colors[i],
           edgecolor='black', linewidth=1.75)

# Labels
ax.set_ylabel("Throughput (samples/sec)")
ax.set_xlabel("Model Architecture")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(frameon=True, ncol=1)
ax.set_xticklabels(models, rotation=10, ha="right")

# Cleaner axes for publication
# ax.spines["top"].set_visible(False)
# ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(
    f"het_tp.pdf",
        dpi=400, bbox_inches="tight"
    )
plt.show()
