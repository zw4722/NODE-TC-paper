"""
Scenario: critical transition (tipping; cusp normal form with a slowly accumulating risk load).

Latent state (z, r): z is the state variable (healthy steady state near −√μ, disease steady state near +√μ); r is a slowly accumulating risk load:
    dz/dt = κ (r + μ_k z − z³)          (cusp normal form; when r exceeds r_c = 2 (μ/3)^{3/2} the healthy steady state disappears and z jumps to the disease state)
    dr/dt = γ_k (r∞,k − r)              (risk load accumulates towards a cluster-specific ceiling)
Observations y = W [z; r] + b (W is D × 2, drawn once per seed and shared across clusters), then standardized per variable; with obs_dim ≥ 2 the observations determine the latent state.
Initial state (same for all clusters): z(0) ≈ −1 (healthy steady state), r(0) ≈ 0, with individual SDs 0.1 and 0.05 (z0_spread = 1).
Cluster prototypes (μ, r∞, γ), with ±5% jitter per seed; time at which z crosses 0 for κ = 3 (time_max = 10; ranges over jitter and initial states in brackets):
    0 stable:               μ = 1, r∞ = 0.2, γ = 0.5   -- r stays below r_c ≈ 0.385; no transition
    1 early transition:     μ = 1, r∞ = 1.2, γ = 0.35  -- about t = 2.3 [1.8, 2.9]
    2 late transition:      μ = 1, r∞ = 1.2, γ = 0.07  -- about t = 7.7 [5.5, 9.6]; about 94% transition within the observation period
    3 intermediate:         μ = 1, r∞ = 1.2, γ = 0.12  -- about t = 5.0 [3.7, 6.6]
    4 high resilience:      μ = 2, r∞ = 0.9, γ = 0.35  -- risk accumulates as fast as in early transition, but r_c ≈ 1.09; no transition
  z does not jump as soon as r exceeds r_c: the flow is slow near where the healthy state disappears (the saddle-node bottleneck), so the transition lags the crossing of r_c.
  For K > 5 the further clusters interpolate the parameters of two prototypes with random weights.
Mathematically, this is the cusp catastrophe normal form with a slowly varying control parameter, the standard model of a "critical transition".
Options: delta (shrinks cluster parameters towards their mean; 0 = identical clusters), kappa (speed of the state variable, default 3), z0_spread.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._scenario import Scenario, ScenarioDynamics, make_streams, run, shrink

PROTOTYPES = [("stable", (1.0, 0.2, 0.5)), ("early_tipping", (1.0, 1.2, 0.35)), ("late_tipping", (1.0, 1.2, 0.07)),
              ("mid_tipping", (1.0, 1.2, 0.12)), ("resilient", (2.0, 0.9, 0.35))]
Z0, Z0_SD, R0_SD = -1.0, 0.1, 0.05


@dataclass
class TippingDynamics(ScenarioDynamics):
    mu: float
    r_inf: float
    gamma: float
    kappa: float = 3.0
    label: str = ""

    rate_names = ("mu", "r_inf", "gamma")

    def __call__(self, t, s):
        z, r = s
        return np.array([self.kappa * (r + self.mu * z - z ** 3), self.gamma * (self.r_inf - r)])


def simulate(num_patients: int = 1000, num_clusters: int = 3, obs_dim: int = 10, static_dim: int = 3,
             num_time_interval: tuple[int, int] = (4, 12), time_max: float = 10.0, missing_rate: float = 0.1,
             noise_std: float = 0.1, seed: int = 42, *, delta: float = 1.0, kappa: float = 3.0,
             z0_spread: float = 1.0, static_r2: float = 0.5, shift_std: float = 0.05, param_cv: float = 0.0,
             missing_mode: str = "visit", standardize: bool = True, oracle: bool = False):
    if obs_dim < 2:
        raise ValueError("tipping requires obs_dim >= 2")
    st = make_streams(seed)
    rd, K, D = st["dyn"], num_clusters, obs_dim

    thetas, labels = [], []
    for k in range(K):
        jit = np.exp(rd.uniform(-0.05, 0.05, size=3))
        i1, i2 = rd.choice(len(PROTOTYPES), size=2, replace=False)
        wmix = rd.uniform(0.3, 0.7)
        if k < len(PROTOTYPES):
            name, th = PROTOTYPES[k][0], np.array(PROTOTYPES[k][1])
        else:
            th = wmix * np.array(PROTOTYPES[i1][1]) + (1 - wmix) * np.array(PROTOTYPES[i2][1])
            name = f"mix_{i1}_{i2}"
        thetas.append(th * jit)
        labels.append(name)
    thetas = shrink(thetas, delta)
    pool = [TippingDynamics(*map(float, thetas[k]), kappa=kappa, label=labels[k]) for k in range(K)]

    W = st["obs"].standard_normal((D, 2)) / np.sqrt(2)
    b = st["obs"].normal(0.0, 1.0, size=D)

    def z0_fn(eta):
        return np.array([Z0 + Z0_SD * z0_spread * eta[0], R0_SD * z0_spread * eta[1]])

    sc = Scenario(
        name="tipping", pool=pool, n_eta=2, z0_fn=z0_fn,
        observe=lambda Z: Z @ W.T + b,
        latent_names=["z_state", "r_load"],
        method="LSODA", rtol=1e-7, atol=1e-9,
        info=dict(delta=delta, kappa=kappa, z0_spread=z0_spread, W=W, b=b, z0=Z0, z0_sd=Z0_SD, r0_sd=R0_SD,
                  r_c=[float(2 * (p.mu / 3) ** 1.5) for p in pool]),
    )
    return run(sc, st, num_patients=num_patients, num_clusters=K, obs_dim=D, static_dim=static_dim,
               num_time_interval=num_time_interval, time_max=time_max, missing_rate=missing_rate,
               noise_std=noise_std, static_r2=static_r2, shift_std=shift_std, param_cv=param_cv,
               missing_mode=missing_mode, standardize=standardize, oracle=oracle)
