"""Cluster the catalogue. This script never opens the label file.

Usage:  python src/train.py            all experiments, a few minutes on a CPU
        python src/train.py --quick    repeat the five main representations only
Writes  runs/<name>.npz                one file per experiment
"""
import argparse
import sys
import time

import numpy as np

import config as cfg
import features
from model import KMeans


class Representation:
    """Turns images into feature vectors. PCA is fitted on the catalogue only."""

    def __init__(self, base, pca=None, cell=cfg.HOG_CELL, standardise=False):
        self.base, self.pca_size, self.cell, self.standardise = base, pca, cell, standardise
        self.pca = self.mean = self.std = None

    def _raw(self, images):
        return features.pixels(images) if self.base == "pixels" else features.hog(images, self.cell)

    def fit_transform(self, images):
        x = self._raw(images)
        if self.standardise:
            self.mean, self.std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
            x = (x - self.mean) / self.std
        if self.pca_size:
            self.pca = features.PCA(self.pca_size).fit(x)
            x = self.pca.transform(x)
        return x

    def transform(self, images):
        x = self._raw(images)
        if self.standardise:
            x = (x - self.mean) / self.std
        return self.pca.transform(x) if self.pca_size else x


def run(name, rep, catalogue, held_out, k=cfg.K, seeds=cfg.RUN_SEEDS):
    """Repeat k-means with several seeds and store assignments, centres and times."""
    start = time.perf_counter()
    x = rep.fit_transform(catalogue)
    feature_seconds = time.perf_counter() - start
    x_held = rep.transform(held_out)

    models, seconds = [], []
    for seed in seeds:
        start = time.perf_counter()
        models.append(KMeans(k, cfg.N_INIT, cfg.MAX_ITER, seed).fit(x))
        seconds.append(time.perf_counter() - start)
    best = min(models, key=lambda m: m.wcss)      # chosen without labels

    stored = dict(
        k=k, dims=x.shape[1], seeds=np.array(seeds),
        labels=np.array([m.labels for m in models], dtype=np.uint8),
        held_out=np.array([m.predict(x_held) for m in models], dtype=np.uint8),
        wcss=np.array([m.wcss for m in models]),
        total_ss=((x - x.mean(axis=0)) ** 2).sum(),
        iterations=np.array([m.iterations for m in models]),
        best=models.index(best), centres=best.centres, history=best.history,
        distance_to_centre=((x - best.centres[best.labels]) ** 2).sum(axis=1) ** 0.5,
        feature_seconds=feature_seconds, kmeans_seconds=np.array(seconds),
    )
    if rep.pca:
        stored.update(evr=rep.pca.evr(), eigenvalues=rep.pca.eigenvalues,
                      pca_mean=rep.pca.mean, pca_components=rep.pca.components)
    np.savez_compressed(cfg.RUNS_DIR / f"{name}.npz", **stored)
    print(f"{name:20s} D={x.shape[1]:4d}  K={k:2d}  WCSS={best.wcss:12.1f}  "
          f"{np.median(seconds):6.2f} s per run", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="repeat only the main table (needs one full run before evaluate.py)")
    quick = parser.parse_args().quick

    if not cfg.IMAGES_FILE.exists():
        sys.exit("Images are missing. Run: python src/prepare_data.py")
    with np.load(cfg.IMAGES_FILE) as data:
        images = data["catalogue"], data["held_out"]
    cfg.RUNS_DIR.mkdir(exist_ok=True)

    # 1. the comparison asked for in the brief
    run("pixels", Representation("pixels"), *images)
    for m in cfg.PCA_SIZES:
        run(f"pca{m}", Representation("pixels", pca=m), *images)
    run("hog", Representation("hog"), *images)
    if quick:
        return

    # 2. parameter study: number of PCA components
    for m in (2, 5, 20, 200):
        run(f"pca{m}", Representation("pixels", pca=m), *images)
    # 3. parameter study: other ways to build the features
    run("pca50_standardised", Representation("pixels", pca=50, standardise=True), *images)
    run("hog_cell4", Representation("hog", cell=4), *images)
    run("hog_pca50", Representation("hog", pca=50), *images)
    # 4. parameter study: number of clusters (three runs per value are enough for the curve)
    few = cfg.RUN_SEEDS[:3]
    for k in (2, 4, 6, 8, 12, 14, 16, 20):
        run(f"pca50_k{k}", Representation("pixels", pca=50), *images, k=k, seeds=few)
        run(f"hog_k{k}", Representation("hog"), *images, k=k, seeds=few)


if __name__ == "__main__":
    main()
