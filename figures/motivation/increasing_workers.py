import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


def thousands_formatter(x, pos):
    if x >= 1000:
        return f"{x/1000:.0f}K"
    return f"{x:.0f}"


def main():
    # Replace these with your measured results
    num_workers = np.array([0, 1, 2, 4, 8])

    # Example placeholder data only
    # Units here are batches/hour
    throughput_resnet18 = np.array([1800, 3200, 4700, 6100, 6400])
    throughput_resnet50 = np.array([900, 1400, 1850, 2200, 2280])

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 12.5,
        "axes.titlesize": 13,
        "axes.linewidth": 1.5,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    })

    fig, ax = plt.subplots(figsize=(3.8, 2.8))

    ax.plot(
        num_workers,
        throughput_resnet18,
        marker="o",
        markersize=5.8,
        linewidth=3.0,
        label="ResNet-18",
    )

    ax.plot(
        num_workers,
        throughput_resnet50,
        marker="s",
        markersize=5.8,
        linewidth=3.0,
        label="ResNet-50",
    )

    ax.set_xlabel("PyTorch data workers")
    ax.set_ylabel("Throughput (batches/hour)")
    ax.set_xticks(num_workers)
    ax.yaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.5)
    ax.legend(frameon=True, loc="lower right", handlelength=1.8)

    plt.tight_layout(pad=0.3)
    plt.savefig("fig_throughput_vs_workers.pdf", bbox_inches="tight", transparent=True)
    plt.show()
    plt.close()


if __name__ == "__main__":
    main()