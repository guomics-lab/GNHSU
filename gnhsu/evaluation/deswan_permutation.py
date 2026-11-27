"""Sufficient statistics for the two-factor DE-SWAN permutation scan."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import erfc


Q = 0.05
BUCKET = 10


class CountScan:
    """Aggregate sufficient statistics once per age and sex before scanning all windows."""

    def __init__(self, values, centers):
        centers = np.asarray(centers, dtype=int)
        self.start = centers[0]
        self.n_ages = len(centers)
        self.n_samples, self.n_proteins = values.shape
        finite = np.isfinite(values)
        clean = np.where(finite, values, 0)
        self.stats = np.ascontiguousarray(np.concatenate([finite, clean, clean**2], axis=1))
        self.sample_index = np.arange(self.n_samples)
        self.ones = np.ones(self.n_samples)
        center = centers - self.start
        self.lower_left = np.maximum(center - BUCKET, 0)
        self.upper_right = np.minimum(center + BUCKET + 1, self.n_ages)
        self.center = center

    def counts(self, age, sex):
        grouping = csr_matrix((self.ones, (sex * self.n_ages + age - self.start, self.sample_index)),
                              shape=(2 * self.n_ages, self.n_samples))
        grouped = (grouping @ self.stats).reshape(2, self.n_ages, 3, self.n_proteins)
        prefix = np.pad(np.cumsum(grouped, axis=1), [(0, 0), (1, 0), (0, 0), (0, 0)])
        low = prefix[:, self.center] - prefix[:, self.lower_left]
        high = prefix[:, self.upper_right] - prefix[:, self.center + 1]
        low_n, low_y, low_yy = (low[:, :, j] for j in range(3))
        high_n, high_y, high_yy = (high[:, :, j] for j in range(3))
        n, y, yy = low_n + high_n, low_y + high_y, low_yy + high_yy
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = high_n / n
            num = (high_y - fraction * y).sum(axis=0)
            den = (low_n * fraction).sum(axis=0)
            gain = num**2 / den
            rss = (yy - y**2 / n).sum(axis=0) - gain
            dof = n.sum(axis=0) - 3
            valid = (dof > 0) & (den > 0) & (rss > 0)
            p = np.where(valid, erfc(np.sqrt(gain * dof / (2 * rss))), np.nan)
        # The last raw p-value meeting the BH step-up boundary determines the rejection count.
        rank = np.arange(1, self.n_proteins + 1)
        cutoff = Q * rank / np.maximum(np.isfinite(p).sum(axis=1, keepdims=True), 1)
        return np.where(np.sort(p, axis=1) < cutoff, rank, 0).max(axis=1)
