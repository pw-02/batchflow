import matplotlib.pyplot as plt

# Data
lookahead = [0, 2, 4, 6, 8, 10, 12]
batchflow = [12.27, 15.57, 20.2, 24.73, 28.11, 31.43, 32.52]
pytorch = [7.024] * len(lookahead)
tensorsocket = [7.145] * len(lookahead)
coordl = [10.914] * len(lookahead)
ideal = [38.31] * len(lookahead)

# Plot aesthetics
plt.figure(figsize=(6, 3.8))
plt.rcParams.update({
    "font.size": 11,
    # "axes.spines.top": False,
    # "axes.spines.right": False,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.frameon": True,
})

# Plot lines
plt.plot(lookahead, batchflow, marker='o', linewidth=2.2, label='BatchFlow (Ours)')
plt.plot(lookahead, pytorch, linestyle='--', linewidth=1.5, label='PyTorch')
plt.plot(lookahead, tensorsocket, linestyle='--', linewidth=1.5, label='TensorSocket')
plt.plot(lookahead, coordl, linestyle='--', linewidth=1.5, label='CoorDL')
plt.plot(lookahead, ideal, linestyle=':', color='gray', linewidth=2.0, label='Ideal')

# Labels and formatting
plt.xlabel('Sampling Lookahead Distance')
plt.ylabel('Throughput (batches/sec)')
plt.legend(ncol=2, fontsize=7)
plt.grid(True, linestyle='--', linewidth=0.6, alpha=0.6)
plt.tight_layout()

# Uncomment to save figure for paper
# plt.savefig("lookahead_scaling.pdf", bbox_inches='tight')

plt.show()
