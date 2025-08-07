import pandas as pd
from collections import defaultdict
import csv

class SimulationReporter:
    def __init__(self, 
                 system_name,
                 workload,
                 cache_capcity,
                 epochs_per_job,
                 batches_per_epoch,
                 num_torch_workers):

        self.system_name = system_name
        self.workload = workload
        self.cache_capcity = cache_capcity
        self.epochs_per_job = epochs_per_job
        self.batches_per_epoch = batches_per_epoch
        self.num_torch_workers = num_torch_workers
        self.batch_loaded_times = {}  # batch_id -> list of times


        self.records = defaultdict(lambda: defaultdict(dict))

    def record(self, job_id, batch_id, event, time, cache_hit=None):
        batch = self.records[job_id][batch_id]
        if event not in batch:
            batch[event] = time
        if cache_hit is not None and "cache_hit" not in batch:
            batch["cache_hit"] = cache_hit

    def batch_started(self, job_id, batch_id, time):
        self.record(job_id, batch_id, "batch_started", time)

    def batch_loaded(self, job_id, batch_id, cache_hit, time):
        self.record(job_id, batch_id, "batch_loaded", time, cache_hit)
                 # Record process time for reuse distance
        if batch_id not in self.batch_loaded_times:
            self.batch_loaded_times[batch_id] = []
        self.batch_loaded_times[batch_id].append(time)

    def gpu_wait_time(self, job_id, batch_id, wait_time):
        batch = self.records[job_id][batch_id]
        if "gpu_idle_time" not in batch:
            batch["gpu_idle_time"] = wait_time

    def batch_processed(self, job_id, batch_id, gpu_start_time, gpu_end_time, gpu_idle_time=0.0, batches_in_cache=0):
        batch = self.records[job_id][batch_id]
        if "gpu_start_time" not in batch:
            batch["gpu_start_time"] = gpu_start_time
        if "gpu_end_time" not in batch:
            batch["gpu_end_time"] = gpu_end_time
        if "gpu_idle_time" not in batch:
            batch["gpu_idle_time"] = gpu_idle_time
        # Optionally, record duration
        if "gpu_duration" not in batch:
            batch["gpu_duration"] = gpu_end_time - gpu_start_time
        if "batches_in_cache" not in batch:
            batch["batches_in_cache"] = batches_in_cache



    def finalize_job_reports(self, output_file="simulation_trace.csv"):
        return
        rows = []
        for job_id, batches in self.records.items():
            for batch_id, metrics in batches.items():
                rows.append({
                    "job_id": job_id,
                    "batch_id": batch_id,
                    "batch_processed": metrics.get("gpu_end_time"),
                    "batch_started": metrics.get("batch_started"),
                    "batch_loaded": metrics.get("batch_loaded"),
                    "gpu_start_time": metrics.get("gpu_start_time"),
                    "gpu_end_time": metrics.get("gpu_end_time"),
                    "gpu_duration": metrics.get("gpu_duration"),
                    "gpu_idle_time": metrics.get("gpu_idle_time"),
                    "cache_hit": metrics.get("cache_hit"),
                    "batches_in_cache": metrics.get("batches_in_cache"),
                    "system_name": self.system_name,
                    "workload": self.workload,
                    "cache_capacity": self.cache_capcity,
                    "epochs_per_job": self.epochs_per_job,
                    "batches_per_epoch": self.batches_per_epoch,
                    "num_torch_workers": self.num_torch_workers,
                })
        df = pd.DataFrame(rows)
        df.sort_values(by=["batch_processed"], inplace=True)
        df.to_csv(output_file, index=False)

        # Compute and print reuse distances
        reuse_distances = []
        with open("batch_reuse_distances.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["batch_id", "reuse_distance", "first_time", "last_time", "num_uses"])
            for batch_id, times in self.batch_loaded_times.items():
                if len(times) > 1:
                    min_time = min(times)
                    max_time = max(times)
                    reuse_distance = max_time - min_time
                    reuse_distances.append(reuse_distance)
                    writer.writerow([batch_id, reuse_distance, min_time, max_time, len(times)])
                else:
                    writer.writerow([batch_id, 0.0, times[0] if times else "", times[0] if times else "", len(times)])