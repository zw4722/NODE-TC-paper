"""Conditional vector fields of the MIMIC-IV K = 4 fit (Fig. 3c, Extended Data Fig. 4).

For a pair of variables (x, y) the other 22 variables are held at a common reference state (cohort median of the
values observed within 3 h of t0). On a grid over the 2nd-98th percentiles of the 6-h patient medians of x and y,
the latent state is obtained from the decoder (identity for q = D) and the velocity of each cluster's ODE is mapped
back to the original units. The 90 % highest-density region of each cluster's 6-h medians marks where the field is
supported by data.

  select  rank all 276 pairs by the weighted dissimilarity of the cluster fields (35 x 35 grids; velocities scaled by
          the standard deviation of each variable)          -> plane_selection_full24.csv, plane_selection_reference.csv
  grids   28 x 28 field grids of all 276 pairs              -> all276_field_grids.parquet, all276_pair_index.csv
Outputs are model-derived grids and density thresholds only; clusters are written as the colour codes of Fig. 3.
Usage: python experiments/mimic_iv/vector_fields.py select|grids
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import gaussian_kde

from node_tc import NODETrajectoryCluster

from common import FIT, OBSERVATIONS, RESULTS, fit_to_code

FIT_ORDER = [0, 3, 1, 2]          # order in which the fit clusters are visited (pairwise comparisons)


def hdr_threshold(density, dx, dy, mass=.90):
    """Density level whose super-level set holds `mass` of the probability."""
    z = np.sort(np.asarray(density).ravel())[::-1]
    idx = min(np.searchsorted(np.cumsum(z * dx * dy), mass * np.sum(z * dx * dy)), len(z) - 1)
    return float(z[idx])


class FieldContext:
    """Fitted model, standardisation, reference state and 6-h patient medians."""

    def __init__(self, fit_dir: Path = FIT, observations: Path = OBSERVATIONS):
        meta = json.loads((fit_dir / "summary.json").read_text())
        self.variables = meta["variables"]
        self.means = np.array([meta["means"][v] for v in self.variables], np.float32)
        self.stds = np.array([meta["stds"][v] for v in self.variables], np.float32)
        self.model = NODETrajectoryCluster.load_model(fit_dir / "model.pt", device="cpu").model_.eval()
        n = len(self.variables)
        if isinstance(self.model.decoder, torch.nn.Identity):
            self.D, self.b = torch.eye(n), torch.zeros(n)
        else:
            self.D, self.b = self.model.decoder.weight.detach(), self.model.decoder.bias.detach()
        lab = pd.read_csv(fit_dir / "cluster_results.csv", usecols=["subject_id", "cluster"])
        lab["subject_id"] = lab.subject_id.astype(str)
        obs = pd.read_parquet(observations, columns=["subject_id", "var_name", "t_hour", "value"])
        obs["subject_id"] = obs.subject_id.astype(str)
        self.obs_all = obs
        self.obs = obs[obs.var_name.isin(self.variables)].merge(lab, on="subject_id", how="inner")
        near = self.obs[self.obs.t_hour.between(-3, 2)]
        ref, rows = [], []
        for v in self.variables:
            q, source = near.loc[near.var_name.eq(v), "value"], "t0 +/- 3 h"
            if q.empty:
                q, source = self.obs.loc[self.obs.var_name.eq(v), "value"], "72-h window"
            ref.append(q.median())
            rows.append({"variable": v, "reference_value": q.median(), "source": source})
        self.ref = np.asarray(ref, np.float32)
        self.reference_table = pd.DataFrame(rows)
        q = self.obs.copy()
        q["bin"] = (np.floor((q.t_hour + 24) / 6) * 6 - 24) + 3
        self.binned = q.groupby(["subject_id", "cluster", "bin", "var_name"], observed=True).value.median().reset_index()

    def field(self, xv: str, yv: str, n_grid: int):
        """Grid and, for each fit cluster, velocity (u, v) in original units and kernel density of the 6-h medians."""
        xi, yi = self.variables.index(xv), self.variables.index(yv)
        q = (self.binned[self.binned.var_name.isin([xv, yv])]
             .pivot(index=["subject_id", "cluster", "bin"], columns="var_name", values="value").dropna().reset_index())
        lox, hix = np.quantile(q[xv], [.02, .98])
        loy, hiy = np.quantile(q[yv], [.02, .98])
        x = np.linspace(lox - .04 * (hix - lox), hix + .04 * (hix - lox), n_grid)
        y = np.linspace(loy - .04 * (hiy - loy), hiy + .04 * (hiy - loy), n_grid)
        X, Y = np.meshgrid(x, y)
        dx, dy = float(np.diff(x).mean()), float(np.diff(y).mean())
        raw = np.tile(self.ref, (X.size, 1))
        raw[:, xi] = X.ravel()
        raw[:, yi] = Y.ravel()
        target = torch.tensor((raw - self.means) / self.stds, dtype=torch.float32)
        z = torch.linalg.lstsq(self.D, (target - self.b).T).solution.T
        out = {}
        for cl in FIT_ORDER:
            pts = q[q.cluster.eq(cl)][[xv, yv]].to_numpy().T
            den = gaussian_kde(pts)(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
            with torch.no_grad():
                der = self.model.ode_funcs[cl](torch.tensor(0.), z) @ self.D.T
            u = (der[:, xi].numpy() * self.stds[xi]).reshape(X.shape)
            v = (der[:, yi].numpy() * self.stds[yi]).reshape(Y.shape)
            out[cl] = dict(u=u, v=v, density=den, hdr90=den >= hdr_threshold(den, dx, dy))
        return X, Y, out


def select(ctx: FieldContext, out: Path) -> None:
    sd = {v: np.std(ctx.obs.loc[ctx.obs.var_name.eq(v), "value"].to_numpy(), ddof=0) for v in ctx.variables}
    rows = []
    for xv, yv in combinations(ctx.variables, 2):
        _, _, f = ctx.field(xv, yv, 35)
        vec = {}
        for cl in FIT_ORDER:
            u, v = f[cl]["u"] / sd[xv], f[cl]["v"] / sd[yv]
            vec[cl] = (u, v, np.hypot(u, v))
        cosvals, diffvals, nvalid = [], [], []
        for a, c in combinations(FIT_ORDER, 2):
            ua, va, sa = vec[a]
            ub, vb, sb = vec[c]
            denom = sa * sb
            valid = f[a]["hdr90"] & f[c]["hdr90"] & (denom > 1e-10)
            weight = np.minimum(sa, sb)
            cosine = (ua * ub + va * vb) / np.where(denom > 1e-10, denom, np.nan)
            diff = np.hypot(ua - ub, va - vb)
            if valid.any() and np.nansum(weight[valid]) > 0:
                cosvals.append(float(np.nansum((1 - cosine[valid]) * weight[valid]) / np.nansum(weight[valid])))
                diffvals.append(float(np.nansum(diff[valid] * weight[valid]) / np.nansum(weight[valid])))
            else:
                cosvals.append(np.nan)
                diffvals.append(np.nan)
            nvalid.append(int(valid.sum()))
        rows.append({"x_variable": xv, "y_variable": yv, "mean_1_minus_weighted_cosine": np.nanmean(cosvals),
                     "mean_weighted_vector_difference": np.nanmean(diffvals), "min_pair_grid_cells": min(nvalid),
                     "mean_pair_grid_cells": np.mean(nvalid),
                     "pairwise_1_minus_cosine": ";".join(f"{x:.5f}" for x in cosvals),
                     "pairwise_difference": ";".join(f"{x:.5f}" for x in diffvals)})
    table = pd.DataFrame(rows).sort_values("mean_1_minus_weighted_cosine", ascending=False)
    table.to_csv(out / "plane_selection_full24.csv", index=False)
    ctx.reference_table.to_csv(out / "plane_selection_reference.csv", index=False)
    print(table.iloc[:10, :4].to_string(index=False))


def grids(ctx: FieldContext, out: Path) -> None:
    code = fit_to_code()
    pairs = list(combinations(ctx.variables, 2))
    rows = []
    for pair_id, (xv, yv) in enumerate(pairs):
        X, Y, f = ctx.field(xv, yv, 28)
        for cl in FIT_ORDER:
            g = f[cl]
            rows.append(pd.DataFrame({"pair_id": pair_id, "x_variable": xv, "y_variable": yv, "cluster": code[cl],
                                      "x_value": X.ravel(), "y_value": Y.ravel(), "u": g["u"].ravel().astype(float),
                                      "v": g["v"].ravel().astype(float), "density": g["density"].ravel(),
                                      "hdr90": g["hdr90"].ravel(), "fit_cluster": cl}))
    pd.concat(rows, ignore_index=True).to_parquet(out / "all276_field_grids.parquet", index=False)
    pd.DataFrame([{"pair_id": i, "x_variable": xv, "y_variable": yv} for i, (xv, yv) in enumerate(pairs)]).to_csv(
        out / "all276_pair_index.csv", index=False)


if __name__ == "__main__":
    out = RESULTS / "vector_fields"
    out.mkdir(parents=True, exist_ok=True)
    {"select": select, "grids": grids}[sys.argv[1]](FieldContext(), out)
