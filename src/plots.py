"""All figures of the project. Nothing here computes a result."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def show(ax, image, **options):
    """Draw one image without axes."""
    ax.imshow(image, **{"cmap": "gray", "interpolation": "nearest", **options})
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_samples(images, labels, path):
    """The first five catalogue images of each class: 50 samples."""
    fig, axes = plt.subplots(5, 10, figsize=(9, 4.9))
    for c in range(10):
        for row, i in enumerate(np.flatnonzero(labels == c)[:5]):
            show(axes[row, c], images[i])
        axes[0, c].set_title(cfg.CLASS_NAMES[c], fontsize=8, loc="center", weight="normal")
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save(fig, path)
