"""The three image representations: pixels, PCA (Lecture 9) and HOG (Lecture 3)."""
import numpy as np

import config as cfg


def pixels(images):
    """Flatten 28 x 28 images to 784 values in [0, 1]."""
    return images.reshape(len(images), -1).astype(np.float64) / 255.0


class PCA:
    """Principal component analysis with the 1/N covariance of Lecture 9.

    C = (1/N) sum (x - m)(x - m)^T,  C u_i = lambda_i u_i,  a_i = (x - m) . u_i
    """

    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, x):
        self.mean = x.mean(axis=0)
        centred = x - self.mean
        covariance = centred.T @ centred / len(x)
        values, vectors = np.linalg.eigh(covariance)      # ascending order
        order = np.argsort(values)[::-1]
        self.eigenvalues = np.clip(values[order], 0, None)
        self.components = vectors[:, order[:self.n_components]].T
        # An eigenvector may be returned as u or -u. Fix the sign so that
        # every computer gives the same coefficients.
        largest = np.abs(self.components).argmax(axis=1)
        signs = np.sign(self.components[np.arange(len(largest)), largest])
        self.components *= signs[:, None]
        return self

    def transform(self, x):
        return (x - self.mean) @ self.components.T

    def inverse(self, a):
        """Rank-M reconstruction x~ = m + sum a_i u_i."""
        return self.mean + a @ self.components

    def evr(self, m=None):
        """Explained-variance ratio EVR(M) = sum_{i<=M} lambda_i / tr C."""
        m = self.n_components if m is None else m
        return self.eigenvalues[:m].sum() / self.eigenvalues.sum()


def soft_votes(magnitude, theta, bins=cfg.HOG_BINS):
    """Split each gradient between its two nearest bin centres c_k = 20k + 10.

    theta is the unsigned orientation in degrees, [0, 180). The bins are circular:
    the last bin (170 deg) is followed by bin 0 (10 deg).
    Returns an array with one extra last axis of length `bins`.
    """
    width = 180.0 / bins
    position = (theta - width / 2) / width
    low = np.floor(position)
    fraction = position - low
    low = low.astype(int) % bins
    high = (low + 1) % bins
    votes = np.zeros(magnitude.shape + (bins,))
    np.put_along_axis(votes, low[..., None], (magnitude * (1 - fraction))[..., None], axis=-1)
    np.put_along_axis(votes, high[..., None], (magnitude * fraction)[..., None], axis=-1)
    return votes


def l2_hys(v, clip=cfg.HOG_CLIP, eps=1e-6):
    """Normalise by the L2 norm, clip at 0.2, normalise again."""
    v = v / np.sqrt((v ** 2).sum(axis=-1, keepdims=True) + eps ** 2)
    v = np.minimum(v, clip)
    return v / np.sqrt((v ** 2).sum(axis=-1, keepdims=True) + eps ** 2)


def cell_histograms(images, cell=cfg.HOG_CELL, bins=cfg.HOG_BINS):
    """Gradient histograms of every cell, shape (N, rows, columns, bins)."""
    n, height, width = images.shape
    if height % cell or width % cell:
        raise ValueError(f"A {height} x {width} image has no whole number of {cell}-pixel cells")
    x = images.astype(np.float64) / 255.0
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
    gx = padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]       # filter [-1, 0, 1]
    gy = padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1]
    magnitude = np.hypot(gx, gy)
    theta = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    votes = soft_votes(magnitude, theta, bins)
    return votes.reshape(n, height // cell, cell, width // cell, cell, bins).sum(axis=(2, 4))


def hog(images, cell=cfg.HOG_CELL, bins=cfg.HOG_BINS, batch=2000):
    """HOG descriptor: 2 x 2-cell blocks, stride of one cell, L2-Hys."""
    parts = []
    for start in range(0, len(images), batch):
        h = cell_histograms(images[start:start + batch], cell, bins)
        blocks = np.concatenate([h[:, :-1, :-1], h[:, :-1, 1:], h[:, 1:, :-1], h[:, 1:, 1:]], axis=-1)
        parts.append(l2_hys(blocks).reshape(len(h), -1))
    return np.concatenate(parts)


def hog_length(width, height, cell, bins=cfg.HOG_BINS):
    """D = ((W - B)/s + 1) ((H - B)/s + 1) n_c B, with B = 2 cells and s = 1 cell."""
    block = 2 * cell
    return ((width - block) // cell + 1) * ((height - block) // cell + 1) * 4 * bins
