"""
Shared machinery for the simulation scenarios (the paper uses tipping.py).

Interface: simulate(...) returns (SimulatedDataset, ScenarioPool); dataset.to_csv() writes
meta.csv / observations.csv / true_observations.csv. Design choices:

1) Separate random streams: clusters, static covariates, static loadings, initial states, visit times, individual parameters, individual offsets, noise, missingness, dynamics parameters and the observation map
   each use their own random stream (SeedSequence.spawn). With the same seed, changing only sigma, the missing rate or one difficulty knob leaves everything else identical for every individual,
   so conditions are strictly paired; the noise is the same set of standard normal draws multiplied by sigma.
2) The initial-state distribution does not depend on the cluster: NODE-TC assumes that an individual shares the initial state across clusters, and clusters differ only in their subsequent dynamics.
3) Static covariates affect the initial state through loadings drawn once per seed; static_r2 = share of initial-state heterogeneity explained by static covariates
   (0 = static covariates unrelated to the data). Static covariates do not affect cluster membership (the NODE-TC prior pi does not depend on covariates).
4) Each variable is standardized by the overall mean and SD of the noise-free trajectories on a reference grid. These depend only on the noise-free trajectories, not on sigma or missingness,
   so sigma is in units of the signal SD and comparable across scenarios.
5) Missingness is either whole-visit (visit) or per variable (variable); the baseline visit is always kept.
6) With param_cv > 0, each individual's rate parameters receive a mean-preserving log-normal perturbation around the cluster values (within-cluster heterogeneity in dynamics,
   a departure from the NODE-TC assumption of shared dynamics within a cluster); default 0.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, ClassVar, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from .dataset import SimulatedDataset, SimulatedSample

logger = logging.getLogger(__name__)

STREAMS = ("dyn", "obs", "label", "static", "loading", "z0", "time", "indiv", "shift", "noise", "miss")


def make_streams(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    return {name: np.random.default_rng(c) for name, c in zip(STREAMS, children)}


def shrink(values, delta: float) -> np.ndarray:
    """values: (K, ...) cluster parameters, shrunk towards the between-cluster mean by delta: delta = 1 unchanged, 0 = all clusters identical.
    For delta in [0, 1] this is a convex combination, so positive parameters stay positive."""
    values = np.asarray(values, dtype=float)
    center = values.mean(axis=0, keepdims=True)
    return center + delta * (values - center)


def _to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


@dataclass
class ScenarioDynamics:
    """Base class for cluster dynamics: autonomous vector field f(z), independent of t. Subclasses are dataclasses; rate_names lists the parameters perturbed by param_cv."""
    rate_names: ClassVar[tuple[str, ...]] = ()

    def __call__(self, t: float, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def n_rates(self) -> int:
        return int(sum(np.asarray(getattr(self, n)).size for n in self.rate_names))

    def individual(self, eps: np.ndarray, cv: float) -> "ScenarioDynamics":
        """Individual dynamics: rate parameters multiplied by exp(cv*eps - cv^2/2) (mean and sign preserved)."""
        if cv <= 0 or not self.rate_names:
            return self
        changes, pos = {}, 0
        for name in self.rate_names:
            v = np.asarray(getattr(self, name), dtype=float)
            e = eps[pos:pos + v.size].reshape(v.shape)
            pos += v.size
            new = v * np.exp(cv * e - cv ** 2 / 2)
            changes[name] = float(new) if v.ndim == 0 else new
        return dataclasses.replace(self, **changes)

    def params(self) -> dict:
        return _to_jsonable({f.name: getattr(self, f.name) for f in dataclasses.fields(self)})


class ScenarioPool(list):
    """List of cluster dynamics plus info: the generating settings and true values."""
    info: dict


@dataclass
class Scenario:
    name: str
    pool: list                                    # cluster-level dynamics
    z0_fn: Callable[[np.ndarray], np.ndarray]     # standardized initial-state heterogeneity eta (n_eta,) -> initial latent state (q,), independent of the cluster
    n_eta: int                                    # dimension of initial-state heterogeneity
    observe: Callable[[np.ndarray], np.ndarray]   # latent states (T, q) -> observations on the original scale (T, D)
    latent_names: Sequence[str]
    time_scale: float = 1.0                       # model time = simulation time x time_scale
    method: str = "LSODA"
    rtol: float = 1e-6
    atol: float = 1e-8
    info: dict = field(default_factory=dict)


def _solve(dyn, z0, grid, sc: Scenario):
    sol = solve_ivp(dyn, (0.0, grid[-1] * sc.time_scale), z0, t_eval=grid * sc.time_scale, method=sc.method,
                    rtol=sc.rtol, atol=sc.atol)
    if not sol.success or sol.y.shape[1] != len(grid) or not np.all(np.isfinite(sol.y)):
        return None
    return sol.y.T


def run(sc: Scenario, streams: dict[str, np.random.Generator], *, num_patients: int, num_clusters: int,
        obs_dim: int, static_dim: int, num_time_interval: tuple[int, int], time_max: float, missing_rate: float,
        noise_std: float, static_r2: float = 0.5, shift_std: float = 0.05, param_cv: float = 0.0,
        missing_mode: str = "visit", standardize: bool = True, oracle: bool = False, n_ref: int = 41,
        ) -> tuple[SimulatedDataset, ScenarioPool]:
    if missing_mode not in ("visit", "variable"):
        raise ValueError(f"missing_mode must be 'visit' or 'variable', got {missing_mode!r}")
    if not 0.0 <= static_r2 <= 1.0:
        raise ValueError(f"static_r2 must lie in [0, 1], got {static_r2}")
    n, K, D = num_patients, num_clusters, obs_dim
    lo, hi = num_time_interval

    # 1) clusters, static covariates, initial-state heterogeneity (independent of the cluster)
    labels = streams["label"].integers(0, K, size=n)
    S = streams["static"].standard_normal((n, static_dim)) if static_dim > 0 else None
    xi = streams["z0"].standard_normal((n, sc.n_eta))
    B = None
    if S is not None and static_r2 > 0:
        B = streams["loading"].standard_normal((static_dim, sc.n_eta))
        B /= np.linalg.norm(B, axis=0, keepdims=True)          # each column of S @ B has variance 1
        eta = np.sqrt(static_r2) * S @ B + np.sqrt(1.0 - static_r2) * xi
    else:
        eta = xi

    # 2) visit times: [lo, hi) visits (including t = 0); the others uniform on (0, time_max)
    times = []
    for _ in range(n):
        n_t = int(streams["time"].integers(lo, hi))
        t = np.concatenate(([0.0], np.sort(streams["time"].uniform(0.0, time_max, size=n_t - 1))))
        for j in range(1, len(t)):
            if t[j] <= t[j - 1]:
                t[j] = t[j - 1] + 1e-6
        times.append(np.clip(t, 0.0, time_max))

    # 3) solve: each individual is integrated on reference grid ∪ visit times; the draws for individual parameter perturbations are fixed and do not depend on param_cv
    n_rates = sc.pool[0].n_rates
    eps_indiv = streams["indiv"].standard_normal((n, n_rates)) if n_rates else np.zeros((n, 0))
    t_ref = np.linspace(0.0, time_max, n_ref)
    z0_all = np.stack([np.asarray(sc.z0_fn(eta[i]), dtype=float) for i in range(n)])
    Z_vis, Y_ref = [None] * n, [None] * n
    ok = np.zeros(n, bool)
    for i in range(n):
        dyn = sc.pool[labels[i]].individual(eps_indiv[i], param_cv)
        grid = np.union1d(t_ref, times[i])
        Z = _solve(dyn, z0_all[i], grid, sc)
        if Z is None:
            logger.warning(f"{sc.name}: ODE failed for patient {i} (cluster {labels[i]})")
            continue
        ok[i] = True
        Z_vis[i] = Z[np.searchsorted(grid, times[i])]
        Y_ref[i] = sc.observe(Z[np.searchsorted(grid, t_ref)])

    # 4) standardization (noise-free trajectories only)
    Yr = np.concatenate([Y_ref[i] for i in range(n) if ok[i]])
    if standardize:
        mu, sd = Yr.mean(0), Yr.std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
    else:
        mu, sd = np.zeros(D), np.ones(D)

    # 5) individual offsets, noise, missingness (always drawn, whether or not the integration succeeded, to keep conditions paired)
    shift = streams["shift"].standard_normal((n, D)) * shift_std
    samples, clean_vis = [], {}
    for i in range(n):
        n_t = len(times[i])
        e = streams["noise"].standard_normal((n_t, D))
        u = streams["miss"].random(n_t if missing_mode == "visit" else (n_t, D))
        if not ok[i]:
            continue
        y_clean = (sc.observe(Z_vis[i]) - mu) / sd
        y = y_clean + shift[i] + noise_std * e
        t_obs = times[i]
        if missing_rate > 0:
            if missing_mode == "visit":
                keep = u >= missing_rate
                keep[0] = True
            else:
                miss = u < missing_rate
                miss[0] = False
                y = np.where(miss, np.nan, y)
                keep = ~np.all(miss, axis=1)
            t_obs, y = t_obs[keep], y[keep]
        s = SimulatedSample(id=i, true_cluster=int(labels[i]), static_vars=S[i] if S is not None else None,
                            t=t_obs, obs=y, t_=times[i], obs_=y_clean)
        s.latent_ = Z_vis[i]          # true latent states (written to true_latent.csv by save_extras)
        s.orig_index_ = i
        samples.append(s)
        clean_vis[i] = y_clean

    n_failed = int((~ok).sum())
    if n_failed:
        logger.warning(f"{sc.name}: {n_failed}/{n} patients skipped due to ODE failure.")

    info = dict(sc.info)
    info.update(mechanism=sc.name, latent_names=list(sc.latent_names), time_scale=sc.time_scale,
                static_r2=static_r2, shift_std=shift_std, param_cv=param_cv, missing_mode=missing_mode,
                standardize=dict(applied=standardize, mean=mu, sd=sd), static_loading=B, n_failed=n_failed,
                clusters=[d.params() for d in sc.pool])

    # 6) optional "oracle" classification given the true initial states and cluster dynamics (maximum observation likelihood), a reference upper bound for separability
    if oracle:
        var = noise_std ** 2 + shift_std ** 2
        pred = []
        for s in samples:
            i = s.orig_index_
            ll = np.full(K, -np.inf)
            for k in range(K):
                Z = _solve(sc.pool[k], z0_all[i], np.union1d(s.t, [time_max]), sc)
                if Z is None:
                    continue
                yk = (sc.observe(Z[:len(s.t)]) - mu) / sd
                r = s.obs - yk
                ll[k] = -0.5 * np.nansum(r ** 2) / var
            pred.append(int(np.argmax(ll)))
        info["oracle_pred"] = pred

    pool = ScenarioPool(sc.pool)
    pool.info = _to_jsonable(info)
    return SimulatedDataset(samples=samples), pool


def save_extras(dataset: SimulatedDataset, pool: ScenarioPool, save_path: str | Path) -> None:
    """Write true_latent.csv (true latent states), scenario.json (cluster parameters, observation map, standardization) and oracle_labels.csv."""
    save_path = Path(save_path)
    info = dict(pool.info)
    names = info.get("latent_names") or None
    rows, idx = [], []
    for s in dataset.samples:
        lat = getattr(s, "latent_", None)
        if lat is None:
            continue
        rows.append(np.concatenate([s.t_[:, None], lat], axis=1))
        idx.extend([s.id] * len(s.t_))
    if rows:
        arr = np.concatenate(rows)
        cols = ["t"] + (list(names) if names and len(names) == arr.shape[1] - 1 else
                        [f"s{j}" for j in range(arr.shape[1] - 1)])
        pd.DataFrame(arr, index=np.array(idx, dtype=int), columns=cols).to_csv(save_path / "true_latent.csv")
    pred = info.pop("oracle_pred", None)
    if pred is not None:
        pd.DataFrame({"id": [s.id for s in dataset.samples], "pred": pred}).to_csv(save_path / "oracle_labels.csv",
                                                                                    index=False)
    with open(save_path / "scenario.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
