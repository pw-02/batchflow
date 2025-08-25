#!/usr/bin/env python3
import argparse
from datetime import datetime
import time
import psutil
import subprocess

try:
    import pynvml  # pip install nvidia-ml-py3
    _HAS_NVML = True
except Exception:
    _HAS_NVML = False


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_bytes_gb(b):
    return b / (1024 ** 3)


def log_system_line(f):
    cpu_usage = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    f.write(
        f"{now_str()} | TYPE:system | "
        f"CPU: {cpu_usage:4.1f}% | "
        f"MEM: {format_bytes_gb(mem.used):.2f}GB/"
        f"{format_bytes_gb(mem.total):.2f}GB ({mem.percent:4.1f}%)\n"
    )


# ---------- GPU logging: NVML or nvidia-smi ----------

def log_gpu_nvidia_smi(f):
    """Fallback: run nvidia-smi and parse utilization + memory lines."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf-8",
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return  # no nvidia-smi

    for line in out.strip().splitlines():
        idx, name, util, mem_used, mem_total, temp = [x.strip() for x in line.split(",")]
        f.write(
            f"{now_str()} | TYPE:gpu | IDX:{idx} | NAME:{name} | "
            f"UTIL:{util:>3}% | MEM:{float(mem_used)/1024:.2f}GB/{float(mem_total)/1024:.2f}GB "
            f"({(float(mem_used)/float(mem_total))*100:4.1f}%) | TEMP:{temp}C\n"
        )


# ---------- Main loop ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_file", required=True)
    ap.add_argument("--interval", type=float, default=3.0, help="seconds between samples")
    args = ap.parse_args()

    # Prime CPU so first call isn't 0.0
    psutil.cpu_percent(None)


    try:
        with open(args.log_file, "a", buffering=1) as f:
            # f.write(f"{now_str()} | TYPE:monitor | msg: started system logger (gpu={'nvml' if use_nvml else 'smi'})\n")
            while True:
                log_system_line(f)
                log_gpu_nvidia_smi(f)
                f.flush()
                time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
