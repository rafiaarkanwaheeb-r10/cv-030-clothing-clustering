"""Every constant of the project in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"

# Images and labels live in separate files on purpose: train.py opens only the
# image files, so the labels cannot influence the clustering.
IMAGES_FILE = PROCESSED_DIR / "images.npz"
LABELS_FILE = PROCESSED_DIR / "labels.npz"

SEED = 42            # draws the 10 000-image sample
N_IMAGES = 10_000    # fixed by the project brief
IMAGE_SIDE = 28

K = 10               # number of product families
RUN_SEEDS = tuple(range(10))  # ten independent k-means runs per representation
N_INIT = 5           # k-means++ restarts inside every run
MAX_ITER = 300

PCA_SIZES = (10, 50, 100)     # fixed by the project brief
HOG_CELL = 7         # 28 / 7 = 4 whole cells; nearest fit to the 8 x 8 cell of Lecture 3
HOG_BINS = 9
HOG_CLIP = 0.2

CLASS_NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
