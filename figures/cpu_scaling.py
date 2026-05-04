import matplotlib.pyplot as plt

# CPU budgets (e.g., 4, 8, 16, 32 cores)
cpu_cores = [4, 8, 16, 32]

# Dummy throughput data (samples/sec) for two jobs
# Job A and Job B throughput when run alone (isolation-tuned)
jobA_isolated = [1500, 3200, 4800, 5200]
jobB_isolated = [1200, 2800, 4300, 5000]

# Job A and Job B throughput when co-located (using isolation-tuned configs)
jobA_colocated = [900, 2100, 3600, 4800]
jobB_colocated = [800, 1900, 3300, 4600]

# Job A and Job B throughput after rebalancing pipeline configs (in co-located setup)
jobA_rebalanced = [1000, 2400, 4100, 5100]
jobB_rebalanced = [1000, 2300, 3900, 4700]

# Plot setup
plt.figure(figsize=(6, 4))

# Plot for Job A
plt.plot(cpu_cores, jobA_isolated, marker='o', linestyle='-', linewidth=2, label='Job A (isolated)')
plt.plot(cpu_cores, jobA_colocated, marker='o', linestyle='--', linewidth=2, label='Job A (co-located)')
plt.plot(cpu_cores, jobA_rebalanced, marker='o', linestyle=':', linewidth=2, label='Job A (rebalanced)')

# Plot for Job B
plt.plot(cpu_cores, jobB_isolated, marker='s', linestyle='-', linewidth=2, label='Job B (isolated)')
plt.plot(cpu_cores, jobB_colocated, marker='s', linestyle='--', linewidth=2, label='Job B (co-located)')
plt.plot(cpu_cores, jobB_rebalanced, marker='s', linestyle=':', linewidth=2, label='Job B (rebalanced)')

# Labels and title
plt.xlabel('CPU Budget (cores)', fontsize=11)
plt.ylabel('Training Throughput (samples/sec)', fontsize=11)
plt.title('Cross-Job Interference Under Shared CPU Budgets', fontsize=12)

# Show legend
plt.legend(fontsize=9, frameon=False, ncol=2)

# Grid and layout
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
plt.tight_layout()

# Show the plot
plt.show()
