"""Clustering quality measured against the true labels (evaluation only)."""
import numpy as np


def contingency(labels, clusters, n_classes=None, k=None):
    """Table n_ij = number of images of class i in cluster j."""
    n_classes = n_classes or labels.max() + 1
    k = k or clusters.max() + 1
    table = np.zeros((n_classes, k), dtype=np.int64)
    np.add.at(table, (labels, clusters), 1)
    return table


def purity(table):
    """Share of images that belong to the majority class of their cluster."""
    return table.max(axis=0).sum() / table.sum()


def adjusted_rand_index(table):
    """Rand index corrected for chance: 0 for a random grouping, 1 for a perfect one."""
    def pairs(n):
        return (n * (n - 1) / 2).sum()

    together = pairs(table)
    same_class, same_cluster = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = same_class * same_cluster / pairs(np.array([table.sum()]))
    maximum = (same_class + same_cluster) / 2
    return 1.0 if maximum == expected else (together - expected) / (maximum - expected)


def mapped_accuracy(table, majority):
    """Purity-style score on new images with a fixed cluster -> class map."""
    return table[majority, np.arange(table.shape[1])].sum() / table.sum()


def class_mixing(table):
    """How often two classes share a cluster, relative to one class with itself.

    p(k|a) is the share of class a that falls in cluster k. A random image of a and
    a random image of b share a cluster with probability P(a,b) = sum_k p(k|a) p(k|b).
    The mixing score is P(a,b) / sqrt(P(a,a) P(b,b)): 0 = never together,
    1 = the clustering cannot tell the two classes apart.
    """
    p = table / table.sum(axis=1, keepdims=True)
    together = p @ p.T
    own = np.sqrt(np.diag(together))
    return together / np.outer(own, own)
