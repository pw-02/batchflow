import os
import re
import statistics

# Base path to search recursively
base_path = r"C:\Users\pw\Desktop\bf-p38xlarge\logs\openimages\nas\tensorsocket\2025-09-16_01-30-38"

# Regex patterns
cpu_pattern = re.compile(r"CPU:\s*([\d\.]+)%")
gpu_pattern = re.compile(r"TYPE:gpu\s+\|\s+IDX:(\d+).*?UTIL:\s*([\d\.]+)%")

for root, dirs, files in os.walk(base_path):
    for file in files:
        if file == "system_resource.log":
            file_path = os.path.join(root, file)
            cpu_values = []
            gpu_values = {}  # {idx: [utils]}

            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    # --- CPU ---
                    if "TYPE:system" in line:
                        match_cpu = cpu_pattern.search(line)
                        if match_cpu:
                            cpu_values.append(float(match_cpu.group(1)))

                    # --- GPU ---
                    if "TYPE:gpu" in line:
                        match_gpu = gpu_pattern.search(line)
                        if match_gpu:
                            idx = int(match_gpu.group(1))
                            util = float(match_gpu.group(2))
                            gpu_values.setdefault(idx, []).append(util)

            # --- Compute averages ---
            print(f"\n📄 {file_path}")
            if cpu_values:
                avg_cpu = statistics.mean(cpu_values)
                print(f"   🧠 Avg CPU Usage: {avg_cpu:.2f}%")
            else:
                print(f"   ⚠️ No CPU data found")

            if gpu_values:
                gpu_avgs = {idx: statistics.mean(utils) for idx, utils in gpu_values.items()}
                overall_avg = statistics.mean(gpu_avgs.values())
                print(f"   🎮 GPU Utilization (avg per GPU):")
                for idx, avg in gpu_avgs.items():
                    print(f"      GPU{idx}: {avg:.2f}%")
                print(f"   🔸 Overall GPU Avg: {overall_avg:.2f}%")
            else:
                print(f"   ⚠️ No GPU data found")
