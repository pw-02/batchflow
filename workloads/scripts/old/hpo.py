import os
import sys
import time
import shlex
import subprocess
from datetime import datetime, timezone
from lightning.pytorch.core.saving import save_hparams_to_yaml

from omegaconf import DictConfig, OmegaConf
import yaml

from reporting.process_reports import gen_workload_level_report

RESOURCE_LOGGER = "workloads/scripts/resource_logger.py"  # your monitor script
MONITOR_INTERVAL = "3"  # seconds, as a string

def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")

def load_batchflow_cfg(config_path: str) -> DictConfig:
        """Load a saved batchflow_config.yaml as a Hydra-style DictConfig."""
        with open(config_path, "r") as f:
            raw_cfg = yaml.safe_load(f)
        return OmegaConf.create(raw_cfg)  # gives you a DictConfig

def main(model_name):
    started = time.perf_counter()

    # Global constants
    ROOT_LOG_DIR = "logs"
    WORKLOAD_TYPE = "hpo"
    WORKLOAD = "imagenet" #cifar10, imagenet
    DATALOADER = "batchflow"  # batchflow, coordl, torch, tensorsocket
    DEFAULT_BATCH_SIZE = 128
    DEFAULT_MAX_EPOCHS = 1
    DEFAULT_SEED = 42
    SIMULATED_GPU_MODE = False  # True for quick testing/debugging, False for real training
    MODEL_NAME = model_name #to test: mobilenetv3_small_075, resnet18, resnet50, vgg16, shufflenet_v2_x2_0
    MODEL_GPU_TIME = 0.042516984
    NUM_TORCH_WORKERS = 8
    # Define jobs with only differing params
    jobs = [
        {"job_id": 0, "gpu": 0, "learning_rate": 0.1, "model_name": MODEL_NAME, "sim_gpu_time": MODEL_GPU_TIME},
        {"job_id": 1, "gpu": 1, "learning_rate": 0.1, "model_name": MODEL_NAME, "sim_gpu_time": MODEL_GPU_TIME},
        {"job_id": 2, "gpu": 2, "learning_rate": 0.1, "model_name": MODEL_NAME, "sim_gpu_time": MODEL_GPU_TIME},
        {"job_id": 3, "gpu": 3, "learning_rate": 0.1, "model_name": MODEL_NAME, "sim_gpu_time": MODEL_GPU_TIME},
    ]

    # Create global log directory with timestamp
    start_timestamp = utc_stamp()
    base_log_dir = os.path.join(ROOT_LOG_DIR, WORKLOAD, WORKLOAD_TYPE, DATALOADER, MODEL_NAME, start_timestamp)
    os.makedirs(base_log_dir, exist_ok=True)

    if DATALOADER == "batchflow":
        bf_config = load_batchflow_cfg("batchflow/conf/config.yaml")
        save_hparams_to_yaml(os.path.join(base_log_dir, "batchflowh.yaml"), bf_config)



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
                "job_id": str(job["job_id"]),
                # IMPORTANT: we set CUDA_VISIBLE_DEVICES per-process, so the visible GPU is index 0 in that child.
                # Keep gpu_id=0 inside the process to avoid mismatches.
                # "gpu_id": "0",
                "gpu_id": job["gpu"],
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
                f"dataloader.num_torch_workers={NUM_TORCH_WORKERS}",
                f"log_dir={base_log_dir}",
                f"num_jobs={len(jobs)}",
                f"workload={WORKLOAD}",
                f"simulation_mode={SIMULATED_GPU_MODE}"
            ]

            # Per-process env: isolate the assigned GPU
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])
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
    # for model_name in ["mobilenetv3_small_075", "resnet18", "resnet50", "vgg16", "shufflenet_v2_x2_0"]:
    #   main(model_name)
      main("mobilenetv3_small_075")
