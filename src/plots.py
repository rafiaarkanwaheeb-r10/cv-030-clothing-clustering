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


BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEQUENTIAL = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
SHORT = ("T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot")


def cluster_order(run, table, images):
    """Clusters sorted by majority class, then by brightness, so equal families line up between rows."""
    labels = run["labels"][int(run["best"])]
    brightness = [images[labels == j].mean() for j in range(table.shape[1])]
    return np.lexsort((brightness, table.argmax(axis=0)))


def centre_images(run, images):
    """One 28 x 28 picture per cluster.

    A pixel centre is already an image. A PCA centre goes back through x~ = m + sum a_i u_i.
    HOG has no inverse, so the mean photo of the cluster members is shown instead."""
    centres = run["centres"]
    if "pca_components" in run and run["pca_components"].shape[1] == 784:
        centres = run["pca_mean"] + centres @ run["pca_components"]
    elif centres.shape[1] != 784:
        labels = run["labels"][int(run["best"])]
        centres = np.array([images[labels == j].mean(axis=0).ravel() / 255 for j in range(len(centres))])
    return centres.reshape(-1, 28, 28).clip(0, 1)


def draw_hog(ax, descriptor, cell=cfg.HOG_CELL, bins=cfg.HOG_BINS):
    """Draw a HOG vector: in each cell, a line along every edge direction, longer for a larger weight."""
    n = 28 // cell
    blocks = descriptor.reshape(n - 1, n - 1, 4, bins)
    cells, seen = np.zeros((n, n, bins)), np.zeros((n, n, 1))
    for q, (dr, dc) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):   # a cell belongs to 1-4 blocks
        cells[dr:dr + n - 1, dc:dc + n - 1] += blocks[:, :, q]
        seen[dr:dr + n - 1, dc:dc + n - 1] += 1
    cells /= seen
    ax.set_facecolor("black")
    for r in range(n):
        for c in range(n):
            for b in range(bins):
                edge = np.deg2rad(20 * b + 10 + 90)       # the edge is perpendicular to the gradient
                half = 0.5 * cell * cells[r, c, b] / max(cells.max(), 1e-9)
                x, y = (c + 0.5) * cell, (r + 0.5) * cell
                ax.plot([x - half * np.cos(edge), x + half * np.cos(edge)],
                        [y - half * np.sin(edge), y + half * np.sin(edge)], color="white", lw=0.9)
    ax.set_xlim(0, 28), ax.set_ylim(28, 0), ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_centre_row(axes, run, table, images, title_size, glyphs=False):
    """One row of cluster pictures with the majority class and its share in the cluster."""
    pictures = None if glyphs else centre_images(run, images)
    for ax, j in zip(axes, cluster_order(run, table, images)):
        if glyphs:
            draw_hog(ax, run["centres"][j])
        else:
            show(ax, pictures[j], vmin=0, vmax=max(pictures[j].max(), 1e-9))
        share = table[:, j].max() / table[:, j].sum()
        ax.set_title(f"{SHORT[table[:, j].argmax()]} {share:.0%}", fontsize=title_size, loc="center", weight="normal", pad=2)


def row_label(ax, text, size=8.5):
    ax.text(-0.12, 0.5, text, transform=ax.transAxes, ha="right", va="center", fontsize=size, color=INK)


def plot_centres(runs, tables, images, names, path):
    fig, axes = plt.subplots(len(names) + 1, 10, figsize=(10.4, 7.2))
    for row, name in enumerate(names):
        draw_centre_row(axes[row], runs[name], tables[name], images, 7.5)
        row_label(axes[row, 0], names[name] if name != "hog" else "HOG 7×7\nmean photo")
    draw_centre_row(axes[-1], runs["hog"], tables["hog"], images, 7.5, glyphs=True)
    row_label(axes[-1, 0], "HOG 7×7\ncentre itself")
    fig.subplots_adjust(wspace=0.06, hspace=0.24)
    save(fig, path)


def plot_contingency(runs, tables, images, names, path):
    fig, axes = plt.subplots(1, len(names), figsize=(11, 4.1), sharey=True)
    for ax, (name, title) in zip(axes, names.items()):
        order = cluster_order(runs[name], tables[name], images)
        share = tables[name][:, order] / tables[name].sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for i, j in np.ndindex(share.shape):
            if share[i, j] >= 0.05:
                ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if share[i, j] > 0.45 else INK)
        ax.set_title(title)
        ax.set_xticks(range(10), [SHORT[tables[name][:, j].argmax()] for j in order], rotation=60, ha="right", fontsize=7.5)
        ax.set_yticks(range(10), cfg.CLASS_NAMES, fontsize=8)
        ax.set_xlabel("cluster (named after its majority class)", fontsize=8)
        ax.grid(False), ax.tick_params(length=0)
    axes[0].set_ylabel("true class")
    fig.suptitle("Percent of each class that falls in each cluster (cells under 5 % are left blank)", fontsize=9, x=0.125, y=0.95, ha="left", color=MUTED)
    fig.subplots_adjust(wspace=0.06)
    save(fig, path)


def draw_mixing(ax, lowest, size):
    values = np.where(np.tri(10, k=-1, dtype=bool), lowest, np.nan)[1:, :-1]
    ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i, j in np.ndindex(values.shape):
        if values[i, j] >= 0.10:
            ax.text(j, i, f"{values[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=size,
                    color="white" if values[i, j] > 0.45 else INK, weight="bold" if values[i, j] >= 0.5 else "normal")
    ax.set_xticks(range(9), SHORT[:-1], rotation=60, ha="right", fontsize=size)
    ax.set_yticks(range(9), SHORT[1:], fontsize=size)
    ax.grid(False), ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_mixing(lowest, path):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    draw_mixing(ax, lowest, 8.5)
    ax.set_title("Lowest mixing score over the five representations\n(1 = never told apart; 0.50 or more = always mixed)", fontsize=9)
    save(fig, path)


def plot_pca_study(study, pixels, cumulative, path):
    sizes = [2, 5, 10, 20, 50, 100, 200]
    runs = [study[f"pca{m}"] for m in sizes]
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(11, 3.1))
    left.plot(range(1, 785), cumulative, color=BLUE, lw=2)
    for m in cfg.PCA_SIZES:
        left.plot(m, cumulative[m - 1], "o", color=BLUE, ms=7, mec="white", mew=1.5)
        left.annotate(f"M={m}: {cumulative[m - 1]:.2f}", (m, cumulative[m - 1]), (5, -13), textcoords="offset points", fontsize=8)
    left.set(title="Explained variance EVR(M)", xscale="log", ylim=(0, 1.03), xlabel="components M")

    middle.errorbar(sizes, [r["ari_mean"] for r in runs], [r["ari_sd"] for r in runs], color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=1.5, elinewidth=1.2)
    middle.axhspan(pixels["ari_mean"] - pixels["ari_sd"], pixels["ari_mean"] + pixels["ari_sd"], color=BLUE, alpha=0.12, lw=0)
    middle.axhline(pixels["ari_mean"], color=BLUE, lw=1.5)
    middle.text(2, pixels["ari_mean"] + pixels["ari_sd"] + 0.006, "raw pixels, mean ± sd", fontsize=8, color=MUTED)
    middle.set(title="ARI after PCA (mean ± sd)", xscale="log", ylim=(0.15, 0.45), xlabel="components M")

    right.plot(sizes, [r["seconds"] for r in runs], color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=1.5)
    right.axhline(pixels["seconds"], color=BLUE, lw=1.5)
    right.text(2, pixels["seconds"] * 0.72, "raw pixels", fontsize=8, color=MUTED)
    right.set(title="Seconds per k-means run", xscale="log", yscale="log", xlabel="components M")
    right.set_yticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    for ax in (left, middle, right):
        ax.set_xticks([2, 10, 50, 200] + ([784] if ax is left else []))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.minorticks_off()
    fig.subplots_adjust(wspace=0.25)
    save(fig, path)


def plot_k_study(study, path):
    ks = [2, 4, 6, 8, 10, 12, 14, 16, 20]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    panels = (("wcss_share", "WCSS / total sum of squares"), ("purity_mean", "Purity"), ("ari_mean", "ARI"))
    for ax, (key, title) in zip(axes, panels):
        for base, name, color in (("pca50", "PCA-50", ORANGE), ("hog", "HOG 7×7", AQUA)):
            values = [study[base if k == 10 else f"{base}_k{k}"][key] for k in ks]
            ax.plot(ks, values, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=name)
        ax.axvline(10, color=AXIS, lw=1, zorder=0)
        ax.set(title=title, xlabel="number of clusters K", ylim=(0, 1 if key != "ari_mean" else 0.5), xticks=[2, 6, 10, 14, 20])
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.subplots_adjust(wspace=0.22)
    save(fig, path)


def plot_failures(failures, images, names, path):
    fig, axes = plt.subplots(len(failures), 10, figsize=(11, 3.3))
    for row, name in enumerate(failures):
        for ax, case in zip(axes[row], failures[name]):
            show(ax, images[case["image"]])
            true, family = (SHORT[cfg.CLASS_NAMES.index(case[key])] for key in ("true_class", "cluster_family"))
            ax.set_title(f"#{case['image']}\n{true}\n→ {family}", fontsize=7.5, loc="center", weight="normal", pad=3)
        row_label(axes[row, 0], names[name])
    fig.subplots_adjust(wspace=0.08, hspace=0.5)
    save(fig, path)


def plot_reconstruction(images, pca, path):
    """Mean, first six principal components, and one photo rebuilt with 10, 50 and 100 of them."""
    fig, axes = plt.subplots(1, 11, figsize=(11, 1.4))
    show(axes[0], pca.mean.reshape(28, 28)), axes[0].set_title("mean", fontsize=8, loc="center", weight="normal")
    for i in range(6):
        u = pca.components[i].reshape(28, 28)
        show(axes[1 + i], u, cmap="RdBu_r", vmin=-abs(u).max(), vmax=abs(u).max())
        axes[1 + i].set_title(f"u{i + 1}", fontsize=8, loc="center", weight="normal")
    x = images[0].reshape(1, -1) / 255.0
    a = pca.transform(x)
    show(axes[7], images[0]), axes[7].set_title("photo", fontsize=8, loc="center", weight="normal")
    for ax, m in zip(axes[8:], cfg.PCA_SIZES):
        show(ax, (pca.mean + a[:, :m] @ pca.components[:m]).reshape(28, 28), vmin=0, vmax=1)
        ax.set_title(f"M={m}", fontsize=8, loc="center", weight="normal")
    fig.subplots_adjust(wspace=0.08)
    save(fig, path)


def plot_report_figure(runs, tables, images, names, path):
    """The single figure of the report, drawn at its printed width so the labels stay readable.

    Three rows are enough: the PCA-10 and PCA-100 centres look like the PCA-50 ones
    (all rows are in cluster_centres.png)."""
    fig, axes = plt.subplots(3, 10, figsize=(7.6, 2.55))
    for row, name in enumerate(("pixels", "pca50", "hog")):
        draw_centre_row(axes[row], runs[name], tables[name], images, 6.1)
        row_label(axes[row, 0], names[name], 7.5)
    fig.subplots_adjust(wspace=0.08, hspace=0.27)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
