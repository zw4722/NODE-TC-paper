"""Group-based multi-trajectory model (GBMTM; Nagin et al., 2018).

Same specification as the Stata/SAS traj procedure for normal outcomes:
  given group j, variable k at time t:  y_ikt ~ N(beta_jk' [1, t, t^2], sigma_k^2)
  - one quadratic trajectory per group and variable
  - residual variance per variable, shared across groups
  - given the group, variables and time points are conditionally independent
  - group membership probabilities pi_j
Estimated by EM with a closed-form weighted least-squares M step, from one start: k-means on each individual's
trajectories linearly interpolated onto a 50-point grid. The interpolation is used for the start only; the model uses
the original observation times. Variables are z-scored over all observations and time is divided by 10.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def load(data_dir):
    obs = pd.read_csv(Path(data_dir) / "observations.csv", index_col=0)
    xcols = [c for c in obs.columns if c.startswith("x")]
    Y = obs[xcols].to_numpy(float)
    Y = (Y - np.nanmean(Y, 0)) / np.nanstd(Y, 0)
    ids, pid = np.unique(obs.index.to_numpy(), return_inverse=True)
    return ids, pid, obs["t"].to_numpy(float) / 10.0, Y


def kmeans_start(pid, t, Y, G, n_grid=50, n_init=1, seed=42):
    """Interpolate each variable of each individual onto a common grid (end values outside the observed range),
    concatenate the variables and run k-means."""
    N = pid.max() + 1
    grid = np.linspace(t.min(), t.max(), n_grid)
    Z = np.zeros((N, n_grid * Y.shape[1]))
    order = np.lexsort((t, pid))
    pid_s, t_s, Y_s = pid[order], t[order], Y[order]
    bounds = np.searchsorted(pid_s, np.arange(N + 1))
    for i in range(N):
        a, b = bounds[i], bounds[i + 1]
        Z[i] = np.concatenate([np.interp(grid, t_s[a:b], Y_s[a:b, k]) for k in range(Y.shape[1])])
    return KMeans(G, n_init=n_init, random_state=seed).fit_predict(Z)


def fit_gbmtm(pid, t, Y, G, degree=2, max_iter=500, tol=1e-7, n_init=1, seed=42):
    """Returns (log-likelihood, group labels, number of EM iterations)."""
    N = pid.max() + 1
    X = np.vander(t, degree + 1, increasing=True)            # rows [1, t, t^2]
    M = np.isfinite(Y).astype(float)                          # variable-level missingness mask
    Y0 = np.nan_to_num(Y)
    n_obs_k = M.sum(0)
    R = np.eye(G)[kmeans_start(pid, t, Y, G, n_init=n_init, seed=seed)] * 0.9 + 0.1 / G   # smoothed k-means start
    prev = -np.inf
    for it in range(max_iter):
        # M step
        pi = R.mean(0).clip(1e-10)
        beta = np.empty((G, degree + 1, Y.shape[1]))
        sse = np.zeros(Y.shape[1])
        for j in range(G):
            w = R[pid, j][:, None] * M
            for k in range(Y.shape[1]):
                Xw = X * w[:, k:k + 1]
                A = X.T @ Xw + 1e-8 * np.eye(degree + 1)
                beta[j, :, k] = np.linalg.solve(A, Xw.T @ Y0[:, k])
            res = (Y0 - X @ beta[j]) * M
            sse += (R[pid, j][:, None] * res ** 2).sum(0)
        sigma2 = (sse / n_obs_k).clip(1e-8)
        # E step
        ll_row = np.empty((len(t), G))
        for j in range(G):
            res = Y0 - X @ beta[j]
            ll_row[:, j] = (M * (-0.5 * np.log(2 * np.pi * sigma2) - res ** 2 / (2 * sigma2))).sum(1)
        ll_unit = np.zeros((N, G))
        np.add.at(ll_unit, pid, ll_row)
        joint = ll_unit + np.log(pi)
        mx = joint.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(joint - mx).sum(1))
        R = np.exp(joint - lse[:, None])
        ll = lse.sum()
        if abs(ll - prev) < tol * abs(ll):
            break
        prev = ll
    return ll, R.argmax(1), it + 1
