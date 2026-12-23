"""k-means with Lloyd's algorithm and k-means++ seeding (Lecture 12)."""
import numpy as np


def squared_distances(x, centres, x_norms=None):
    """||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2 for every point and centre, shape (N, K).

    ||x||^2 never changes, so callers that loop can compute it once and pass it in."""
    if x_norms is None:
        x_norms = (x ** 2).sum(axis=1)
    d = x_norms[:, None] - 2 * (x @ centres.T) + (centres ** 2).sum(axis=1)
    return np.maximum(d, 0)      # rounding can give tiny negative values


def kmeans_plus_plus(x, k, rng):
    """Pick the first seed at random, then each next seed with probability
    proportional to its squared distance from the nearest seed so far."""
    x_norms = (x ** 2).sum(axis=1)
    centres = [x[rng.integers(len(x))]]
    nearest = squared_distances(x, centres[0][None], x_norms)[:, 0]
    for _ in range(k - 1):
        total = nearest.sum()
        p = nearest / total if total > 0 else None     # None: all points equal
        centres.append(x[rng.choice(len(x), p=p)])
        nearest = np.minimum(nearest, squared_distances(x, centres[-1][None], x_norms)[:, 0])
    return np.array(centres)


class KMeans:
    """Minimise WCSS = sum_k sum_{x in S_k} ||x - c_k||^2.

    WCSS never increases, but the result can be a local minimum. `n_init`
    restarts are therefore run and the one with the lowest WCSS is kept.
    """

    def __init__(self, k, n_init=5, max_iter=300, seed=0):
        self.k, self.n_init, self.max_iter, self.seed = k, n_init, max_iter, seed

    def fit(self, x, seeds=None):
        """`seeds` (K x D) replaces k-means++ and gives a single run."""
        if not 1 <= self.k <= len(x):
            raise ValueError(f"k must be between 1 and {len(x)}, got {self.k}")
        rng = np.random.default_rng(self.seed)
        starts = [np.asarray(seeds, float)] if seeds is not None else (
            kmeans_plus_plus(x, self.k, rng) for _ in range(self.n_init))
        self.wcss = np.inf
        for start in starts:
            labels, centres, history = self._lloyd(x, start)
            if history[-1] < self.wcss:
                self.labels, self.centres = labels, centres
                self.history, self.wcss = history, history[-1]
        self.iterations = len(self.history)
        return self

    def _lloyd(self, x, centres):
        labels, history = None, []
        x_norms = (x ** 2).sum(axis=1)
        for _ in range(self.max_iter):
            distances = squared_distances(x, centres, x_norms)      # assign
            new_labels = distances.argmin(axis=1)
            nearest = distances[np.arange(len(x)), new_labels]
            history.append(nearest.sum())
            if labels is not None and np.array_equal(new_labels, labels):
                break                                               # nothing moved
            labels = new_labels
            centres = self._update(x, labels, nearest)              # update
        return new_labels, centres, history

    def _update(self, x, labels, nearest):
        """Each centre moves to the mean of its points. An empty cluster restarts
        at the point that is farthest from its own centre."""
        counts = np.bincount(labels, minlength=self.k)
        members = np.zeros((self.k, len(x)))
        members[labels, np.arange(len(x))] = 1.0
        centres = members @ x / np.maximum(counts, 1)[:, None]
        empty = np.flatnonzero(counts == 0)
        if len(empty):
            centres[empty] = x[np.argsort(nearest)[::-1][:len(empty)]]
        return centres

    def predict(self, x):
        """Assign new points to the nearest learned centre."""
        return squared_distances(x, self.centres).argmin(axis=1)
