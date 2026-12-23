"""Short live demo: cluster the catalogue now and look up single photos.

Usage:  python src/demo.py                      PCA-50 and HOG, about 5 seconds
        python src/demo.py --image 9989 2048    also show where these photos land
"""
import argparse
import sys

import numpy as np

import config as cfg
import metrics
from model import KMeans
from train import Representation


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=int, nargs="*", default=[], help=f"catalogue index, 0 to {cfg.N_IMAGES - 1}")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not cfg.IMAGES_FILE.exists():
        sys.exit("Images are missing. Run: python src/prepare_data.py")
    if any(not 0 <= i < cfg.N_IMAGES for i in args.image):
        sys.exit(f"--image needs numbers from 0 to {cfg.N_IMAGES - 1}")
    images = np.load(cfg.IMAGES_FILE)["catalogue"]
    y = np.load(cfg.LABELS_FILE)["catalogue"].astype(int)      # used only for the scores below

    for name, rep in (("PCA-50", Representation("pixels", pca=50)), ("HOG 7x7", Representation("hog"))):
        km = KMeans(cfg.K, cfg.N_INIT, cfg.MAX_ITER, args.seed).fit(rep.fit_transform(images))
        table = metrics.contingency(y, km.labels, 10, cfg.K)
        family = table.argmax(axis=0)
        print(f"\n{name}: purity {metrics.purity(table):.3f}, ARI {metrics.adjusted_rand_index(table):.3f}")
        print("  WCSS per iteration:", " ".join(f"{w:.0f}" for w in km.history[:6]), "...", f"{km.wcss:.0f}")
        for i in args.image:
            j = km.labels[i]
            print(f"  photo {i}: true class {cfg.CLASS_NAMES[y[i]]}, placed in the {cfg.CLASS_NAMES[family[j]]} "
                  f"cluster ({table[family[j], j] / table[:, j].sum():.0%} pure)")


if __name__ == "__main__":
    main()
