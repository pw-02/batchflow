import matplotlib.pyplot as plt

heterogeneity = [0, 10, 25, 50]

gpu_util_system  = [0.99, 0.97, 0.92, 0.85]
gpu_util_coordl  = [0.99, 0.94, 0.80, 0.60]
gpu_util_tsocket = [0.99, 0.95, 0.86, 0.72]

plt.figure(figsize=(6.5, 3.8))
plt.plot(heterogeneity, gpu_util_system,  marker="o", label="SYSTEM")
plt.plot(heterogeneity, gpu_util_coordl,  marker="o", label="CoorDL")
plt.plot(heterogeneity, gpu_util_tsocket, marker="o", label="TensorSocket")

plt.xlabel("Job speed heterogeneity (±%)")
plt.ylabel("GPU utilization")
plt.ylim(0, 1.0)
plt.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()
