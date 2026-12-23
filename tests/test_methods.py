"""Checks of our own PCA, HOG, k-means and metrics.

Expected numbers come from the solved examples in the course notes and slides,
or from scikit-learn as an independent implementation. No dataset is needed.
"""
import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans
from sklearn.decomposition import PCA as SkPCA
from sklearn.metrics import adjusted_rand_score

import features
import metrics
from model import KMeans


@pytest.fixture
def blobs():
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 6, (4, 12))
    labels = rng.integers(4, size=600)
    return centres[labels] + rng.normal(size=(600, 12)), labels


# ---------- PCA, Lecture 9 ----------

def test_pca_question_9_2_of_the_notes():
    x = np.array([[2, 1], [1, 2], [4, 4], [5, 3], [3, 5]], float)
    pca = features.PCA(1).fit(x)
    assert pca.mean == pytest.approx([3, 3])
    assert pca.eigenvalues == pytest.approx([3, 1])
    assert pca.evr(1) == pytest.approx(0.75)
    a = pca.transform(x)
    assert a[:, 0] == pytest.approx([-2.1213, -2.1213, 1.4142, 1.4142, 1.4142], abs=1e-4)
    error = ((x - pca.inverse(a)) ** 2).sum(axis=1).mean()
    assert error == pytest.approx(1.0)           # equals the discarded eigenvalue


def test_pca_error_is_the_sum_of_discarded_eigenvalues(blobs):
    x, _ = blobs
    pca = features.PCA(5).fit(x)
    error = ((x - pca.inverse(pca.transform(x))) ** 2).sum(axis=1).mean()
    assert error == pytest.approx(pca.eigenvalues[5:].sum())


def test_pca_matches_scikit_learn(blobs):
    x, _ = blobs
    ours, theirs = features.PCA(4).fit(x), SkPCA(4).fit(x)
    assert np.abs(ours.transform(x)) == pytest.approx(np.abs(theirs.transform(x)))
    assert ours.evr() == pytest.approx(theirs.explained_variance_ratio_.sum())


# ---------- HOG, Lecture 3 ----------

def test_soft_voting_question_3_3_of_the_notes():
    g = np.array([(6, 8), (0, -4), (-2, 2 * np.sqrt(3)), (5, 0)])
    magnitude = np.hypot(g[:, 0], g[:, 1])
    theta = np.rad2deg(np.arctan2(g[:, 1], g[:, 0])) % 180
    h = features.soft_votes(magnitude, theta).sum(axis=0)
    assert h == pytest.approx([2.5, 0, 8.435, 1.565, 4, 2, 2, 0, 2.5], abs=1e-3)
    assert h.sum() == pytest.approx(magnitude.sum())


def test_l2_hys_question_3_4_of_the_notes():
    v = features.l2_hys(np.array([0, 1, 8, 2, 0, 0, 4, 0, 2], float))
    assert v == pytest.approx([0, 0.256, 0.483, 0.483, 0, 0, 0.483, 0, 0.483], abs=1e-3)


def test_hog_length_formula():
    assert features.hog_length(64, 128, 8) == 3780          # Question 3.5
    images = np.random.default_rng(0).integers(0, 256, (3, 28, 28))
    assert features.hog(images, cell=7).shape == (3, features.hog_length(28, 28, 7)) == (3, 324)
    assert features.hog(images, cell=4).shape == (3, features.hog_length(28, 28, 4)) == (3, 1296)


def test_hog_ignores_contrast():
    image = np.random.default_rng(1).integers(0, 100, (1, 28, 28))
    assert features.hog(image) == pytest.approx(features.hog(image * 2), abs=1e-6)


def test_hog_rejects_a_cell_size_that_does_not_fit():
    with pytest.raises(ValueError):
        features.hog(np.zeros((1, 28, 28)), cell=8)


# ---------- k-means, Lecture 12 ----------

def test_kmeans_question_12_1_of_the_notes():
    x = np.array([[2, 2], [3, 2], [2, 3], [8, 8], [9, 8], [8, 9]], float)
    km = KMeans(2).fit(x, seeds=x[:2])
    assert km.history == pytest.approx([208, 15.94, 2.667], abs=5e-3)
    assert km.labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert km.centres == pytest.approx(np.array([[7 / 3, 7 / 3], [25 / 3, 25 / 3]]))


def test_kmeans_example_on_slide_19():
    x = np.array([[1, 1], [1.5, 2], [3, 3.5], [5, 7], [3.5, 5], [4.5, 5]])
    km = KMeans(2).fit(x, seeds=x[[0, 3]])
    assert km.history == pytest.approx([22.0, 9.17], abs=5e-3)


def test_wcss_never_increases(blobs):
    km = KMeans(7, n_init=1, seed=3).fit(blobs[0])
    assert all(b <= a + 1e-9 for a, b in zip(km.history, km.history[1:]))


def test_kmeans_matches_scikit_learn_from_the_same_seeds(blobs):
    x, _ = blobs
    ours = KMeans(6).fit(x, seeds=x[:6])
    theirs = SkKMeans(6, init=x[:6], n_init=1, tol=0, algorithm="lloyd").fit(x)
    assert ours.wcss == pytest.approx(theirs.inertia_)
    assert ours.labels.tolist() == theirs.labels_.tolist()


def test_kmeans_is_reproducible_and_never_leaves_a_cluster_empty(blobs):
    x, _ = blobs
    first, second = KMeans(9, seed=1).fit(x), KMeans(9, seed=1).fit(x)
    assert first.labels.tolist() == second.labels.tolist()
    # two far seeds own no point in the first step and must be revived
    seeds = np.vstack([x[:3], np.full((2, 12), 1e3)])
    assert len(set(KMeans(5).fit(x, seeds=seeds).labels)) == 5


def test_kmeans_rejects_impossible_k():
    with pytest.raises(ValueError):
        KMeans(5).fit(np.zeros((3, 2)))


# ---------- purity, ARI and class mixing ----------

def test_metrics_by_hand():
    table = np.array([[4, 1], [0, 5]])
    assert metrics.purity(table) == pytest.approx(0.9)
    assert metrics.adjusted_rand_index(np.diag([3, 4, 5])) == pytest.approx(1.0)


def test_ari_matches_scikit_learn():
    rng = np.random.default_rng(2)
    a, b = rng.integers(5, size=400), rng.integers(7, size=400)
    b[:200] = a[:200]
    table = metrics.contingency(a, b)
    assert metrics.adjusted_rand_index(table) == pytest.approx(adjusted_rand_score(a, b))


def test_class_mixing_limits():
    apart = metrics.class_mixing(np.array([[10, 0], [0, 10]]))
    same = metrics.class_mixing(np.array([[6, 4], [6, 4]]))
    assert apart[0, 1] == 0 and same[0, 1] == pytest.approx(1.0)
