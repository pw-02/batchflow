import os
import sys
import time
import shlex
import subprocess
from datetime import datetime, timezone

from reporting.process_reports import gen_workload_level_report

RESOURCE_LOGGER = "workloads/scripts/resource_logger.py"  # your monitor script
MONITOR_INTERVAL = "3"  # seconds, as a string

#mobilenetv3_small_075, resnet18, resnet50, resnet34, vgg16, shufflenet_v2_x2_0
model_name = "mobilenetv3_small_075" #to test: mobilenetv3_small_075, resnet18, resnet50, vgg16, shufflenet_v2_x2_0
workloads_specs ={
    "imagenet": {
        "jobs": [
            {"job_idx": 0,"job_id": "1", "gpu": 0, "learning_rate": 0.1, "model_name": model_name, "sim_gpu_time": 0.042516984},
            {"job_idx": 1, "job_id": "2", "gpu": 1, "learning_rate": 0.1, "model_name": model_name, "sim_gpu_time": 0.104419951},
            {"job_idx": 2, "job_id": "3", "gpu": 2, "learning_rate": 0.1, "model_name": model_name, "sim_gpu_time": 0.33947309},
            {"job_idx": 3, "job_id": "4", "gpu": 3, "learning_rate": 0.1, "model_name": model_name, "sim_gpu_time": 0.574980298},
        ],
        "default_max_epochs": 1,
        "default_batch_size": 128},
    "cifar10": {
        "jobs": [
            {"job_idx": 0,"job_id": "mobilenet", "gpu": 0, "learning_rate": 0.1, "model_name": "mobilenetv3_small_075", "sim_gpu_time": 0.0042516984},
            {"job_idx": 1, "job_id": "resnet18", "gpu": 1, "learning_rate": 0.1, "model_name": "resnet18", "sim_gpu_time": 0.0104419951},
            {"job_idx": 2, "job_id": "resnet50", "gpu": 2, "learning_rate": 0.1, "model_name": "resnet50", "sim_gpu_time": 0.033947309},
            {"job_idx": 3, "job_id": "resnet34", "gpu": 3, "learning_rate": 0.1, "model_name": "resnet34", "sim_gpu_time": 0.0574980298},
        ],
        "default_max_epochs": 2,
        "default_batch_size": 128},
    "openimages": {
        "jobs": [
            {"job_idx": 0,"job_id": "vit_b_32", "gpu": 0, "learning_rate": 0.1, "model_name": "vit_b_32", "sim_gpu_time": 0.042516984},
            {"job_idx": 1, "job_id": "vit_small_patch32_224", "gpu": 1, "learning_rate": 0.1, "model_name": "vit_small_patch32_224", "sim_gpu_time": 0.104419951},
            {"job_idx": 2, "job_id": "levit_128", "gpu": 2, "learning_rate": 0.1, "model_name": "levit_128", "sim_gpu_time": 0.33947309},
            {"job_idx": 3, "job_id": "mixer_b32_224", "gpu": 3, "learning_rate": 0.1, "model_name": "mixer_b32_224", "sim_gpu_time": 0.574980298},
        ],
        "default_max_epochs": 1,
        "default_batch_size": 128},
    "coco": {
        "jobs": [
            {"job_idx": 0,"job_id": "albef1", "gpu": 0, "learning_rate": 0.1, "model_name": "albef1", "sim_gpu_time": 0.39, "config_file": "coco1"},
            {"job_idx": 1, "job_id": "albef2", "gpu": 1, "learning_rate": 0.1, "model_name": "albef2", "sim_gpu_time": 0.22, "config_file": "coco2"},
            {"job_idx": 2, "job_id": "albef3", "gpu": 2, "learning_rate": 0.1, "model_name": "albef3", "sim_gpu_time": 0.20, "config_file": "coco3"},
            {"job_idx": 3, "job_id": "albef4", "gpu": 3, "learning_rate": 0.1, "model_name": "albef4", "sim_gpu_time": 0.29, "config_file": "coco4"},
        ],
        "default_max_epochs": 2,
        "default_batch_size": 128
    }
}

def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")


def main():
    started = time.perf_counter()
    # Global constants
    ROOT_LOG_DIR = "logs"
    WORKLOAD_TYPE = "hpo"
    WORKLOAD = "imagenet" #cifar10, imagenet, openimages, coco
    DATALOADER = "torch"  # tensorsocket, disdl, coordl, torch
    DEFAULT_BATCH_SIZE = workloads_specs[WORKLOAD]["default_batch_size"]
    DEFAULT_MAX_EPOCHS = workloads_specs[WORKLOAD]["default_max_epochs"]
    DEFAULT_SEED = 42
    SIMULATED_GPU_MODE = False  # True for quick testing/debugging, False for real training
    NUM_TORCH_WORKERS = 8
    # Define jobs with only differing params
    jobs: list = workloads_specs[WORKLOAD]["jobs"]

    if DATALOADER == 'tensorsocket':
        #add in an extra job for the producer
        if WORKLOAD == "coco":
            jobs.insert(0, {"job_idx": -1,"job_id": "producer", "gpu": 3, "learning_rate": 0.1, "model_name": "albef4", "sim_gpu_time": 0.39, "config_file": "coco4"})
        else:
            jobs.insert(0, {"job_idx": -1,"job_id": "producer", "gpu": 0, "learning_rate": 0.1, "model_name": jobs[0]['model_name'], "sim_gpu_time": 0.0})

    # Create global log directory with timestamp
    start_timestamp = utc_stamp()
    base_log_dir = os.path.join(ROOT_LOG_DIR, WORKLOAD, WORKLOAD_TYPE, DATALOADER, start_timestamp, jobs[1]['model_name'])
    os.makedirs(base_log_dir, exist_ok=True)

    # Start resource logging/heartbeat processes ---
    python_cmd = sys.executable
    processes = []
    per_job_monitors = []

    # --- Global resource logger for the launcher itself ---
    global_resource_log = os.path.join(base_log_dir, "system_resource.log")
    global_monitor = subprocess.Popen([
        python_cmd, RESOURCE_LOGGER,
        "--log_file", global_resource_log,
        "--interval", MONITOR_INTERVAL
        # "--pid", str(os.getpid()),
    ])

    try:
        for job in jobs:
            # Per-job parameters (Hydra overrides must be strings)
            job_params = {
                "job_idx": job["job_idx"],
                "job_id": str(job["job_id"]),
                # IMPORTANT: we set CUDA_VISIBLE_DEVICES per-process, so the visible GPU is index 0 in that child.
                # Keep gpu_id=0 inside the process to avoid mismatches.
                # "gpu_id": "0",
                "seed": str(DEFAULT_SEED),
                "model_name": job["model_name"],
                "learning_rate": str(job.get("learning_rate", 0.1)),
                "batch_size": str(DEFAULT_BATCH_SIZE),
                "max_epochs": str(DEFAULT_MAX_EPOCHS),
                "weight_decay": str(0.0001),
                "sim_gpu_time": str(job.get("sim_gpu_time"))
            }

            # Build command line with Hydra-style overrides
            cmd = [
                python_cmd,
                "workloads/run.py",
                *(f"workload.{k}={v}" for k, v in job_params.items()),
                f"dataloader={DATALOADER}",
                f"log_dir={base_log_dir}/{job['job_id']}",
                f"num_jobs={len(jobs) - (1 if DATALOADER=='tensorsocket' else 0)}",  # exclude producer from num_jobs
                f"simulation_mode={SIMULATED_GPU_MODE}",
                f"dataloader.num_torch_workers={NUM_TORCH_WORKERS}"
            ]

            if WORKLOAD == "coco":
                config_file = job.get("config_file", None)
                cmd.append(f"workload={config_file}")
            else:
                f"workload={WORKLOAD}",




            if DATALOADER == 'tensorsocket':
                if job["job_id"] == "producer":
                    cmd.append("dataloader.is_producer=True")
                    # cmd.append("accelerator=cpu")  # force CPU for producer
                else:
                    cmd.append("dataloader.is_producer=False")
            if DATALOADER == 'coordl':
                cmd.append(f"dataloader.num_jobs={len(jobs)}")

            # Per-process env: isolate the assigned GPU
            
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(job["gpu"]) if job["job_id"] != "producer" else "0"
            env["HYDRA_FULL_ERROR"] = "1"

            print(f"Launching job {job['job_id']} on physical GPU {job['gpu']} with command:\n{shlex.join(cmd)}")
            proc = subprocess.Popen(cmd, env=env)
            processes.append(proc)
            time.sleep(2)  # small stagger

        # Wait for all jobs to complete
        for proc in processes:
            proc.wait()

    except KeyboardInterrupt:
        print("\nInterrupted. Terminating child processes...")
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    finally:
       if global_monitor.poll() is None:
            global_monitor.terminate()
            try:
                global_monitor.wait(timeout=3)
            except subprocess.TimeoutExpired:
                global_monitor.kill()
    end_timestamp = utc_stamp()


    print("All training jobs completed.")
    print(f"Workload started at UTC: {start_timestamp} | ended at UTC: {end_timestamp}")
    print(f"Workload Time: {time.perf_counter() - started:.2f} seconds")

    print("Generating Reports...")
    gen_workload_level_report(base_log_dir, global_resource_log)
    print("Reports generated successfully. Exiting...")


if __name__ == "__main__":
    main()
