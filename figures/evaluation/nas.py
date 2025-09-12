import os
import re
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# ---------------------------
# Global style (publication)
# ---------------------------
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine", "Libertine", "Times"],
    "axes.labelsize": 13,
    "font.size": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

coordl_label = "CoorDL (re-impl.)"
tensorsocket_label = "TensorSocket"
batchflow_label = "BatchFlow"  # your system

visual_map_plot = {
    coordl_label: {"color": "#A3B6CE", "hatch": ""},
    tensorsocket_label: {"color": "#EB9B07", "hatch": ".."},
    # batchflow_label: {"color": "#214207", "hatch": "//"},
    batchflow_label: {"color": "#000000", "hatch": "//"},

}

# ---------------------------
# Helper: column resolver
# ---------------------------
def normalize_cols(df):
    """
    Return a mapping from normalized tokens to original columns and a convenience lookup.
    Normalization: lowercase, strip, collapse spaces, remove surrounding brackets, unify separators.
    """
    norm_to_orig = {}
    for c in df.columns:
        norm = c.lower()
        norm = norm.replace("(", "").replace(")", "").replace("$", "")
        norm = re.sub(r"\s+", " ", norm.strip())
        norm_to_orig[norm] = c
    return norm_to_orig

def find_col(df, candidates, required=True):
    """
    candidates: list of regex patterns to try in normalized space
    """
    norm = normalize_cols(df)
    keys = list(norm.keys())

    for pat in candidates:
        rx = re.compile(pat)
        for k in keys:
            if rx.fullmatch(k) or rx.search(k):
                return norm[k]
    if required:
        raise KeyError(f"Could not find any of: {candidates}\nAvailable columns: {list(df.columns)}")
    return None

def get_system_cols(df, sys_key):
    """
    sys_key in {"batchflow","tensorsocket","coordl"}
    Returns dict of resolved columns for throughput, compute, io, transform, epoch_cost (may be None).
    Handles legacy prefixes:
      - disdl_* -> batchflow_*
      - tensortsocket_* (typo) -> tensorsocket_*
      - recourd(l)/recoordl/coordl_* -> coordl_*
    Also tolerates variants of units and spacing.
    """
    # map system to legacy aliases used as prefixes
    prefix_aliases = {
        "batchflow": [r"batchflow", r"disdl"],
        "tensorsocket": [r"tensorsocket", r"tensortsocket"],
        "coordl": [r"coordl", r"rec?oordl", r"reco?ordl"],
    }
    pfx = prefix_aliases[sys_key]

    # common metric stems
    thr_stems = [r"throughput", r"throughput samples/s", r"throughput batches/s", r"throughput samples per s", r"throughput batches per s"]
    comp_stems = [r"compute"]
    io_stems = [r"io"]
    trans_stems = [r"transform", r"preprocess", r"transformations?"]
    cost_stems = [r"epoch cost", r"cost per epoch", r"cost/epoch"]

    # Build candidate regex lists
    def cand(prefixes, stems):
        out = []
        for pf in prefixes:
            for st in stems:
                # patterns like: "disdl_throughput(samples/s)" -> normalized "disdl throughput samples/s"
                out.append(rf"{pf}\s*[_ ]\s*{st}")
                out.append(rf"{pf}\s+{st}")
                out.append(rf"{pf}{st}")
        return out

    thr_cands   = cand(pfx, thr_stems)
    comp_cands  = cand(pfx, comp_stems)
    io_cands    = cand(pfx, io_stems)
    trans_cands = cand(pfx, trans_stems)
    cost_cands  = cand(pfx, cost_stems)

    return {
        "throughput": find_col(df, thr_cands),
        "compute":    find_col(df, comp_cands),
        "io":         find_col(df, io_cands),
        "transform":  find_col(df, trans_cands),
        "epoch_cost": find_col(df, cost_cands, required=False),
    }

# ---------------------------
# Cost calculator (fallback)
# ---------------------------
def compute_epoch_costs(throughput, samples_per_epoch, compute_cost_per_hour, cache_cost_per_hour=0.0, num_concurrent=1):
    """
    If epoch cost column is missing, compute:
      time_hours = (samples_per_epoch / throughput) / 3600  (if throughput is samples/sec)
      per-model compute cost shares the instance hourly cost equally across 'num_concurrent' models.
      total epoch cost = time_hours * (compute_cost_per_hour/num_concurrent + cache_cost_per_hour)
    """
    throughput = np.asarray(throughput, dtype=float)
    time_hours = (samples_per_epoch / throughput) / 3600.0
    per_model_hourly = (compute_cost_per_hour / max(num_concurrent,1)) + cache_cost_per_hour
    return time_hours * per_model_hourly

# ---------------------------
# Percentage breakdown
# ---------------------------
def compute_percentage_breakdown(compute, io, transform):
    total = np.array(compute, dtype=float) + np.array(io, dtype=float) + np.array(transform, dtype=float)
    # Avoid division by zero
    total[total == 0] = 1.0
    return (
        np.array(compute, dtype=float) / total * 100.0,
        np.array(io, dtype=float) / total * 100.0,
        np.array(transform, dtype=float) / total * 100.0,
    )

# ---------------------------
# Plotting functions
# ---------------------------
def plot_epoch_time(models, tsocket_times, coordl_times, batchflow_times, savepath=None):
    systems = [tensorsocket_label, coordl_label, batchflow_label]
    epoch_times = {
        tensorsocket_label: tsocket_times,
        coordl_label: coordl_times,
        batchflow_label: batchflow_times,
    }

    fig, ax = plt.subplots(figsize=(4.25, 2.7))
    x = np.arange(len(models))
    bar_width = 0.28

    for i, sys in enumerate(systems):
        ax.bar(
            x + (i - len(systems)/2) * bar_width + bar_width/2,
            epoch_times[sys],
            width=bar_width,
            label=sys,
            color=visual_map_plot[sys]["color"],
            edgecolor="black",
            hatch=visual_map_plot[sys]["hatch"],
            linewidth=0.8,
        )

    ax.set_ylabel("Epoch time (min)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, max(max(v) for v in epoch_times.values()) * 1.5)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.8)
    fig.tight_layout(pad=0.3)

    if savepath:
        plt.savefig(savepath, bbox_inches="tight", dpi=300, transparent=True)
    plt.show()

def plot_epoch_cost(models, tsocket_costs, coordl_costs, batchflow_costs, savepath=None):
    systems = [tensorsocket_label, coordl_label, batchflow_label]
    epoch_costs = {
        tensorsocket_label: tsocket_costs,
        coordl_label: coordl_costs,
        batchflow_label: batchflow_costs,
    }

    fig, ax = plt.subplots(figsize=(4.25, 2.7))
    x = np.arange(len(models))
    bar_width = 0.28

    for i, sys in enumerate(systems):
        ax.bar(
            x + (i - len(systems)/2) * bar_width + bar_width/2,
            epoch_costs[sys],
            width=bar_width,
            label=sys,
            color=visual_map_plot[sys]["color"],
            edgecolor="black",
            hatch=visual_map_plot[sys]["hatch"],
            linewidth=0.8,
        )

    ax.set_ylabel("Cost/epoch ($)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax.set_ylim(0, max(max(v) for v in epoch_costs.values()) * 1.5)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.8)
    fig.tight_layout(pad=0.3)

    if savepath:
        plt.savefig(savepath, bbox_inches="tight", dpi=300, transparent=True)
    plt.show()
def plot_breakdown(models, coordl_parts, tsocket_parts, batchflow_parts, savepath=None):
    """
    Stacked side-by-side bars:
      - System identity = bar color (BatchFlow/TensorSocket/CoorDL)
      - Breakdown component = hatch pattern (GPU / Transform / I/O)
      - Two legends: systems (color), components (hatch)
    """
    import matplotlib.ticker as mtick

    # --- Setup ---
    fig, ax = plt.subplots(figsize=(4.25, 2.7))
    x = np.arange(len(models))
    bar_width = 0.28
    edgecolor = "black"
    lw = 0.8
    alpha = 0.95

    # Systems in left→right order
    systems = [tensorsocket_label, coordl_label, batchflow_label]
    parts_by_sys = {
        tensorsocket_label: tsocket_parts,
        coordl_label: coordl_parts,
        batchflow_label: batchflow_parts,
    }

    # Colors for systems (pulled from your visual_map_plot)
    sys_colors = {s: visual_map_plot[s]["color"] for s in systems}

    # Hatches for components (shared across systems)
    comp_order = ["GPU", "Transform", "I/O"]  # bottom→top order
    comp_hatch = {"GPU": "", "Transform": "..", "I/O": "//"}

    # --- Draw stacked bars (side-by-side per model) ---
    for i, sys in enumerate(systems):
        gpu_pct, io_pct, trans_pct = parts_by_sys[sys]  # NOTE: your tuple order was (compute, io, transform)
        # Reorder to match comp_order = ["GPU", "Transform", "I/O"]
        comp = np.asarray(gpu_pct, dtype=float)
        trans = np.asarray(trans_pct, dtype=float)
        io   = np.asarray(io_pct, dtype=float)

        dx = x + (i - len(systems)/2) * bar_width + bar_width/2

        # bottom -> GPU
        ax.bar(
            dx, comp, bar_width,
            color=sys_colors[sys], hatch=comp_hatch["GPU"],
            edgecolor=edgecolor, linewidth=lw, alpha=alpha
        )
        # middle -> Transform
        ax.bar(
            dx, trans, bar_width,
            bottom=comp,
            color=sys_colors[sys], hatch=comp_hatch["Transform"],
            edgecolor=edgecolor, linewidth=lw, alpha=alpha
        )
        # top -> I/O
        ax.bar(
            dx, io, bar_width,
            bottom=comp + trans,
            color=sys_colors[sys], hatch=comp_hatch["I/O"],
            edgecolor=edgecolor, linewidth=lw, alpha=alpha
        )

    # --- Axes styling ---
    ax.set_ylabel("Time breakdown (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylim(0, max(0,100) * 1.25)

    ax.yaxis.set_major_formatter(mtick.PercentFormatter(100))
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    # Optional: faint separators between model groups
    for xline in x + bar_width * 1.5:
        ax.axvline(xline, color="0.9", linewidth=0.6, zorder=0)
# --- Legend: components only ---
    comp_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="white",
                    edgecolor="black", hatch=comp_hatch[c], label=c)
        for c in comp_order
    ]
    ax.legend(
        handles=comp_handles,
        loc="upper center",
        ncol=3,  # all in one row
        frameon=True, framealpha=0.9
    )


    fig.tight_layout(pad=0.3)
    if savepath:
        plt.savefig(savepath, bbox_inches="tight", dpi=300, transparent=True)
    plt.show()

# ---------------------------
# Workload config (your paths)
# ---------------------------
basepath = r"C:\Users\pw\OneDrive - University of Nevada, Reno\Projects\Dataloading\batchflow-results"

workloads = {
    "imagenet": {
        "samples_per_epoch": 1281167,
        "samples_per_batch": 128,
        "ec2_instance_cost_per_hour": 12.24,
        "summary": os.path.join(basepath, "imagenet_nas", "jobsummary.csv"),
        "serverless_cache_cost_per_hour": 0.40,   # BatchFlow cache
        "coordl_cache_cost_per_hour": 1.82,       # CoorDL Redis
        "share_compute_across_models": True,      # per-epoch compute cost split across concurrent models
    },
    "openimages": {
        "samples_per_epoch": 9000000,
        "samples_per_batch": 128,
        "ec2_instance_cost_per_hour": 12.24,
        "summary": os.path.join(basepath, "openimages_nas", "jobsummary.csv"),
        "serverless_cache_cost_per_hour": 0.40,
        "coordl_cache_cost_per_hour": 1.82,
        "share_compute_across_models": True,
    },
    "coco": {
        "samples_per_epoch": 118287,
        "samples_per_batch": 128,
        "ec2_instance_cost_per_hour": 12.24,
        "summary": os.path.join(basepath, "coco_nas", "jobsummary.csv"),
        "serverless_cache_cost_per_hour": 0.40,
        "coordl_cache_cost_per_hour": 1.82,
        "share_compute_across_models": True,
    },
}

# ---------------------------
# Driver
# ---------------------------
for workload_name, cfg in workloads.items():
    df = pd.read_csv(cfg["summary"])
    if "model" not in df.columns:
        # Try a flexible match for the model column
        model_col = find_col(df, [r"model", r"models?"], required=True)
        df.rename(columns={model_col: "model"}, inplace=True)

    models = list(df["model"])

    # Resolve columns for each system robustly
    bf_cols  = get_system_cols(df, "batchflow")
    ts_cols  = get_system_cols(df, "tensorsocket")
    cd_cols  = get_system_cols(df, "coordl")

    # Extract arrays
    bf_thr = df[bf_cols["throughput"]].to_numpy(dtype=float)
    ts_thr = df[ts_cols["throughput"]].to_numpy(dtype=float)
    cd_thr = df[cd_cols["throughput"]].to_numpy(dtype=float)

    # Epoch time (minutes) from throughput (samples/sec)
    samples_per_epoch = cfg["samples_per_epoch"]
    bf_time_min = (samples_per_epoch / bf_thr) / 60.0
    ts_time_min = (samples_per_epoch / ts_thr) / 60.0
    cd_time_min = (samples_per_epoch / cd_thr) / 60.0

    # Percent breakdowns
    bf_parts = compute_percentage_breakdown(df[bf_cols["compute"]], df[bf_cols["io"]], df[bf_cols["transform"]])
    ts_parts = compute_percentage_breakdown(df[ts_cols["compute"]], df[ts_cols["io"]], df[ts_cols["transform"]])
    cd_parts = compute_percentage_breakdown(df[cd_cols["compute"]], df[cd_cols["io"]], df[cd_cols["transform"]])

    # Epoch cost ($): use CSV column if present, otherwise compute
    n_models = max(1, len(models))
    share = n_models if cfg.get("share_compute_across_models", False) else 1
    compute_price = cfg["ec2_instance_cost_per_hour"]

    # BatchFlow: compute + serverless cache
    if bf_cols["epoch_cost"] and bf_cols["epoch_cost"] in df.columns:
        bf_cost = df[bf_cols["epoch_cost"]].to_numpy(dtype=float)
    else:
        bf_cost = compute_epoch_costs(
            throughput=bf_thr,
            samples_per_epoch=samples_per_epoch,
            compute_cost_per_hour=compute_price,
            cache_cost_per_hour=cfg.get("serverless_cache_cost_per_hour", 0.0),
            num_concurrent=share,
        )

    # TensorSocket: compute only (no central cache cost)
    if ts_cols["epoch_cost"] and ts_cols["epoch_cost"] in df.columns:
        ts_cost = df[ts_cols["epoch_cost"]].to_numpy(dtype=float)
    else:
        ts_cost = compute_epoch_costs(
            throughput=ts_thr,
            samples_per_epoch=samples_per_epoch,
            compute_cost_per_hour=compute_price,
            cache_cost_per_hour=0.0,
            num_concurrent=share,
        )

    # CoorDL: compute + Redis cache
    if cd_cols["epoch_cost"] and cd_cols["epoch_cost"] in df.columns:
        cd_cost = df[cd_cols["epoch_cost"]].to_numpy(dtype=float)
    else:
        cd_cost = compute_epoch_costs(
            throughput=cd_thr,
            samples_per_epoch=samples_per_epoch,
            compute_cost_per_hour=compute_price,
            cache_cost_per_hour=cfg.get("coordl_cache_cost_per_hour", 0.0),
            num_concurrent=share,
        )
    
    

    # ---- PLOTS ----
    plot_epoch_time(models, ts_time_min, cd_time_min, bf_time_min, savepath=f"{workload_name}_epoch_time.pdf")
    plot_epoch_cost(models, ts_cost, cd_cost, bf_cost, savepath=f"{workload_name}_epoch_cost.pdf")
    plot_breakdown(models, cd_parts, ts_parts, bf_parts, savepath=f"{workload_name}_breakdown.pdf")