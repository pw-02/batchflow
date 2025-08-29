import os
import re
import statistics

base_path = r"C:\Users\pw\Desktop\bf-sch\logs\imagenet\hpo\coordl-synced"

cpu_pattern = re.compile(r"CPU:\s*([\d\.]+)%")

for root, dirs, files in os.walk(base_path):
    for file in files:
        if file == "system_resource.log":
            file_path = os.path.join(root, file)
            cpu_values = []
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "TYPE:system" in line:
                        match = cpu_pattern.search(line)
                        if match:
                            cpu_values.append(float(match.group(1)))
            if cpu_values:
                avg_cpu = statistics.mean(cpu_values)
                print(f"{file_path} -> Avg CPU Usage: {avg_cpu:.2f}%")
            else:
                print(f"{file_path} -> No CPU data found")
