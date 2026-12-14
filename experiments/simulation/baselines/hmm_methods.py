"""Hidden Markov model and dynamic time warping baselines of the simulation study.

Grid-HMM: mixture of hidden Markov models (Smyth, 1997) on trajectories interpolated onto a common 50-point grid.
    Start: k-means on the concatenated grid vectors. Iterate: fit one Gaussian HMM per cluster (4 hidden states,
    diagonal covariance, 50 iterations), reassign each individual by log pi_j + log p(sequence | HMM_j); stop when the
    memberships no longer change, after 20 rounds, or when a reassignment would empty a cluster (the previous
    solution is kept).
HMM mixture: the same hard-EM mixture of Gaussian HMMs (3 hidden states) on the original, unequal-length observation
    sequences (spacing between observations ignored), from a random partition.
DTW k-means: k-means with dynamic time warping (tslearn) on the original sequences, DBA centroids.
Each variable is z-scored over all observations. Every method uses a single start (seed 42), including the k-means
that initializes the HMM state means.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn import hmm
from sklearn.cluster import KMeans


def fit_gaussian_hmm(X, lengths, n_states, seed):
    """Gaussian HMM with diagonal covariance; state means initialized by a single k-means run."""
    m = hmm.GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=50, random_state=seed,
                        min_covar=1e-3, init_params="stc")
    m.means_ = KMeans(n_clusters=n_states, random_state=seed, n_init=1).fit(X).cluster_centers_
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, lengths)
    return m


# ---------------------------------------------------------------- Grid-HMM
def load_grid(data_dir, n_grid=50):
    obs = pd.read_csv(Path(data_dir) / "observations.csv", index_col=0)
    xcols = [c for c in obs.columns if c.startswith("x")]
    obs[xcols] = (obs[xcols] - obs[xcols].mean()) / obs[xcols].std()
    grid = np.linspace(obs["t"].min(), obs["t"].max(), n_grid)
    ids = np.sort(obs.index.unique())
    X = np.zeros((len(ids), n_grid, len(xcols)))
    for i, (_, g) in enumerate(obs.sort_values("t").groupby(level=0, sort=True)):
        for d, c in enumerate(xcols):
            X[i, :, d] = np.interp(grid, g["t"].to_numpy(), g[c].to_numpy())
    return ids, X


def grid_hmm(X, K, n_states=4, max_iter=20, seed=42):
    """Returns (labels, number of rounds, stopping reason)."""
    N = len(X)
    lab = KMeans(K, n_init=1, random_state=seed).fit_predict(X.reshape(N, -1))
    ll = np.zeros((N, K))
    for it in range(max_iter):
        if len(np.unique(lab)) < K:
            return lab, it, "empty_cluster_at_start"
        models = [fit_gaussian_hmm(X[idx].reshape(-1, X.shape[2]), [X.shape[1]] * len(idx), n_states, seed)
                  for idx in (np.where(lab == k)[0] for k in range(K))]
        for k, m in enumerate(models):
            ll[:, k] = [m.score(x) for x in X]
        ll = np.where(np.isfinite(ll), ll, -1e12)
        logpi = np.log(np.bincount(lab, minlength=K) / N)
        new = np.argmax(ll + logpi, axis=1)
        if np.array_equal(new, lab):
            return lab, it + 1, "converged"
        if len(np.unique(new)) < K:
            return lab, it + 1, "empty_cluster_kept_previous"
        lab = new
    return lab, max_iter, "max_iter"


# ---------------------------------------------------------------- original sequences
def load_sequences(data_dir):
    obs = pd.read_csv(Path(data_dir) / "observations.csv", index_col=0)
    xcols = [c for c in obs.columns if c.startswith("x")]
    obs[xcols] = (obs[xcols] - obs[xcols].mean()) / obs[xcols].std()
    obs = obs.reset_index().rename(columns={obs.index.name or "index": "id"}).sort_values(["id", "t"])
    ids = np.sort(obs["id"].unique())
    seqs = [g[xcols].to_numpy() for _, g in obs.groupby("id", sort=True)]
    return ids, seqs


def dtw_kmeans(seqs, K, seed=42):
    from tslearn.clustering import TimeSeriesKMeans
    from tslearn.utils import to_time_series_dataset
    X = to_time_series_dataset(seqs)          # NaN-padded; DTW is computed on the true lengths
    return TimeSeriesKMeans(n_clusters=K, metric="dtw", max_iter=50, n_init=1, random_state=seed).fit_predict(X)


def _score(m, s):
    """Log-likelihood of one sequence; very short sequences can leave a hidden state unvisited, and hmmlearn then
    refuses to score (all-zero transition row): such values are set to -1e12, as non-finite values."""
    try:
        v = m.score(s)
    except ValueError:
        return -1e12
    return v if np.isfinite(v) else -1e12


def hmm_mixture(seqs, K, n_states=3, iters=15, seed=42):
    rng = np.random.default_rng(seed)
    N = len(seqs)
    lab = rng.integers(0, K, size=N)
    for _ in range(iters):
        models = []
        for k in range(K):
            idx = np.where(lab == k)[0]
            if len(idx) < 5:                      # nearly empty cluster: refill with random individuals
                idx = rng.choice(N, size=max(5, N // (2 * K)), replace=False)
            X = np.concatenate([seqs[i] for i in idx])
            models.append(fit_gaussian_hmm(X, [len(seqs[i]) for i in idx], n_states, seed))
        ll = np.array([[_score(m, s) for m in models] for s in seqs])
        logpi = np.log(np.bincount(lab, minlength=K) / N + 1e-6)
        new = np.argmax(ll + logpi, axis=1)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab
