import os
import json
import time
import psutil
import threading
import argparse
import numpy as np
import pynvml  # pip install nvidia-ml-py3


class ResourceMonitor:
    def __init__(self, interval=1, flush_interval=10, file_path='resource_usage_metrics.json'):
        self.interval = interval
        self.flush_interval = flush_interval
        self.file_path = file_path
        self.metrics = []
        self.running = True
        self.start_time = time.time()
        self.total_cpu_usage = 0
        self.count = 0
        self.last_flush_time = self.start_time

        # init NVML
        try:
            pynvml.nvmlInit()
            self.device_count = pynvml.nvmlDeviceGetCount()
            self.gpu_available = self.device_count > 0
        except Exception as e:
            print(f"Error initializing NVML: {e}")
            self.gpu_available = False
            self.device_count = 0

        self.thread = threading.Thread(target=self.collect_metrics, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.running = False
        self.thread.join()
        self.flush_metrics()

    def collect_metrics(self):
        while self.running:
            cpu_usage = psutil.cpu_percent(interval=None)

            gpu_usages = []
            gpu_mems = []
            if self.gpu_available:
                for i in range(self.device_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpu_usages.append(util.gpu)
                    gpu_mems.append(mem.used / (1024 ** 3))  # GB
            else:
                gpu_usages = [0]
                gpu_mems = [0]

            self.total_cpu_usage += cpu_usage
            self.count += 1
            avg_cpu_usage = self.total_cpu_usage / self.count

            elapsed_time = time.time() - self.start_time
            metrics = {
                "timestamp": time.time(),
                "elapsed_time": elapsed_time,
                "CPU Usage (%)": cpu_usage,
                "Average CPU Usage (%)": avg_cpu_usage,
                "GPU Usage (%)": gpu_usages,   # list per GPU
                "GPU Memory (GB)": gpu_mems    # list per GPU
            }

            self.metrics.append(metrics)

            current_time = time.time()
            if current_time - self.last_flush_time >= self.flush_interval:
                self.flush_metrics()
                self.last_flush_time = current_time

            time.sleep(self.interval)

    def flush_metrics(self):
        if os.path.exists(os.path.dirname(self.file_path)) or os.path.dirname(self.file_path) == '':
            with open(self.file_path, 'a') as f:
                for metric in self.metrics:
                    f.write(json.dumps(metric) + "\n")
            self.metrics.clear()


def main():
    parser = argparse.ArgumentParser(description="Start or stop the resource monitor.")
    parser.add_argument('action', choices=['start', 'stop'], help="Action to perform: 'start' or 'stop'")
    parser.add_argument('--interval', type=int, default=1, help="Interval between metric collection (seconds)")
    parser.add_argument('--flush_interval', type=int, default=10, help="Interval between metric flushes (seconds)")
    parser.add_argument('--file_path', default='resource_usage_metrics.json', help="File path for saving metrics")
    args = parser.parse_args()

    monitor = ResourceMonitor(interval=args.interval, flush_interval=args.flush_interval, file_path=args.file_path)

    if args.action == 'start':
        print("Starting Resource Monitor...")
        monitor.start()
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Stopping Resource Monitor...")
            monitor.stop()
    elif args.action == 'stop':
        print("Stopping Resource Monitor...")
        monitor.stop()


if __name__ == "__main__":
    main()
