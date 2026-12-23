"""Read the raw archives, draw the 10 000-image sample and look at 50 of them.

Usage:  python src/prepare_data.py
Writes  data/processed/images.npz   catalogue + held-out images (no labels inside)
        data/processed/labels.npz   labels, opened only by evaluate.py
        results/dataset_summary.json, results/samples.png
"""
import gzip
import json
import sys

import numpy as np

import config as cfg


def read_idx(path):
    """Read one gzip IDX file (images: magic 2051, labels: magic 2049)."""
    with gzip.open(path, "rb") as handle:
        data = handle.read()
    magic = int.from_bytes(data[:4], "big")
    if magic not in (2049, 2051):
        raise ValueError(f"{path.name} is not an IDX image or label file")
    dims = magic - 2048  # 1 for labels, 3 for images
    shape = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * dims).reshape(shape)


def draw_sample(n_total, n_wanted, seed):
    """Random indices without replacement. Labels are not used, so the sample is
    not stratified: a catalogue without labels could not be balanced either."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=n_wanted, replace=False))


def count_shared_images(a, b):
    """Number of images of b that also occur, pixel for pixel, in a."""
    known = {image.tobytes() for image in a}
    return sum(image.tobytes() in known for image in b)


def main():
    try:
        train_images = read_idx(cfg.RAW_DIR / "train-images-idx3-ubyte.gz")
        train_labels = read_idx(cfg.RAW_DIR / "train-labels-idx1-ubyte.gz")
        held_images = read_idx(cfg.RAW_DIR / "t10k-images-idx3-ubyte.gz")
        held_labels = read_idx(cfg.RAW_DIR / "t10k-labels-idx1-ubyte.gz")
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. Run: python data/download_data.py")

    index = draw_sample(len(train_images), cfg.N_IMAGES, cfg.SEED)
    images, labels = train_images[index], train_labels[index]

    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cfg.RESULTS_DIR.mkdir(exist_ok=True)
    np.savez_compressed(cfg.IMAGES_FILE, catalogue=images, held_out=held_images, index=index)
    np.savez_compressed(cfg.LABELS_FILE, catalogue=labels, held_out=held_labels)

    summary = {
        "dataset": "Fashion-MNIST (Zalando Research)",
        "catalogue_images": len(images),
        "catalogue_source": f"random sample of the 60 000 training images, seed {cfg.SEED}",
        "held_out_images": len(held_images),
        "held_out_source": "official 10 000-image test file",
        "image_shape": list(images.shape[1:]),
        "pixel_range": [int(images.min()), int(images.max())],
        "duplicates_inside_catalogue": len(images) - len({i.tobytes() for i in images}),
        "images_shared_with_held_out": count_shared_images(images, held_images),
        "catalogue_images_per_class": dict(zip(cfg.CLASS_NAMES, np.bincount(labels, minlength=10).tolist())),
    }
    (cfg.RESULTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    from plots import plot_samples
    plot_samples(images, labels, cfg.RESULTS_DIR / "samples.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
