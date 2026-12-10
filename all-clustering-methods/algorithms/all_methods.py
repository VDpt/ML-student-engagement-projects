"""Implementations and wrappers for the eight clustering methods in the lecture."""
import numpy as np
from sklearn.cluster import (
    AgglomerativeClustering, BisectingKMeans, DBSCAN, HDBSCAN, KMeans,
    SpectralClustering,
)
from sklearn.metrics import pairwise_distances
from sklearn.mixture import GaussianMixture


def kmeans(x, k=3):
    return KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(x)


def kmedoids(x, k=3, max_iter=100):
    distances = pairwise_distances(x)
    medoids = [int(np.argmin(distances.sum(axis=1)))]
    while len(medoids) < k:
        nearest = distances[:, medoids].min(axis=1)
        nearest[medoids] = -1
        medoids.append(int(np.argmax(nearest)))
    medoids = np.asarray(medoids)
    for _ in range(max_iter):
        labels = distances[:, medoids].argmin(axis=1)
        prior = medoids.copy()
        for group in range(k):
            members = np.flatnonzero(labels == group)
            if len(members):
                costs = distances[np.ix_(members, members)].sum(axis=1)
                medoids[group] = members[costs.argmin()]
        if np.array_equal(prior, medoids):
            break
    return distances[:, medoids].argmin(axis=1)


def agglomerative(x, k=3):
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)


def divisive(x, k=3):
    return BisectingKMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(x)


def dbscan(x):
    # Search a small transparent parameter grid and retain a useful multi-cluster result.
    candidates = []
    for eps in (0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.4, 1.7, 2.0):
        for min_samples in (4, 5, 8):
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x)
            groups = set(labels) - {-1}
            if len(groups) >= 2 and np.mean(labels == -1) <= 0.20 and _silhouette(x, labels) is not None:
                candidates.append((_silhouette(x, labels), labels, eps, min_samples))
    if not candidates:
        return DBSCAN(eps=1.0, min_samples=5).fit_predict(x), "eps=1.0, min_samples=5 (fallback)"
    score, labels, eps, min_samples = max(candidates, key=lambda row: row[0])
    return labels, f"eps={eps}, min_samples={min_samples}"


def hdbscan(x):
    labels = HDBSCAN(min_cluster_size=10, min_samples=5, copy=True).fit_predict(x)
    return labels, "min_cluster_size=10, min_samples=5"


def gaussian_mixture(x, k=3):
    return GaussianMixture(n_components=k, random_state=42, n_init=5).fit_predict(x)


def spectral(x, k=3):
    return SpectralClustering(
        n_clusters=k, affinity="nearest_neighbors", n_neighbors=15,
        random_state=42, assign_labels="kmeans",
    ).fit_predict(x)


def _silhouette(x, labels):
    from sklearn.metrics import silhouette_score
    labels = np.asarray(labels)
    keep = labels != -1
    kept = labels[keep]
    if len(kept) < 3 or len(np.unique(kept)) < 2 or len(np.unique(kept)) >= len(kept):
        return None
    return float(silhouette_score(x[keep], kept))


METHODS = {
    "01_kmeans": ("K-Means", kmeans),
    "02_kmedoids": ("K-Medoids", kmedoids),
    "03_agglomerative": ("Agglomerative", agglomerative),
    "04_divisive": ("Divisive / Bisecting K-Means", divisive),
    "05_dbscan": ("DBSCAN", dbscan),
    "06_hdbscan": ("HDBSCAN", hdbscan),
    "07_gaussian_mixture": ("Gaussian Mixture Model", gaussian_mixture),
    "08_spectral": ("Spectral Clustering", spectral),
}
