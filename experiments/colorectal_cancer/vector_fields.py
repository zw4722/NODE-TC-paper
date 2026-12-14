"""Conditional vector fields of the colorectal cancer K = 3 fit (Fig. 4c, Extended Data Fig. 6).

All variables are held at a common reference state (cohort medians of the values in the first 6 months, t = 0 included)
except the two of a plane. The latent state matching each grid point is found by least squares through the decoder (the
identity at latent dimension 14) and the cluster's vector field is decoded back to the two variables.

Screen: each of the C(14, 2) = 91 planes is scored on a 35 x 35 grid by between-cluster direction divergence
(1 - cosine of the SD-standardised flow directions, weighted by the smaller speed, inside both clusters' 90 % density
regions, averaged over the three cluster pairs). A plane is eligible if every cluster pair shares at least 100 grid
cells; the twelve highest-scoring eligible planes are taken, each variable at most twice.
Planes: the twelve planes on a 45 x 45 grid with CEA, CA242 and CA125 on log10 axes; flow in display coordinates,
speed in SD of the raw variable per year.

Writes to results/crc/vector_fields/: field_pair_screen.csv, field_planes12.npz, field_planes12_meta.json
(model-derived grids and density thresholds only).
Usage: python experiments/colorectal_cancer/vector_fields.py
"""
import json
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from scipy.stats import gaussian_kde

from common import FIELDS, LOG_VARS, VARIABLES, labels, load_model, read_long

REF_WINDOW = (0.0, 0.5)
SCREEN_N, GRID_N = 35, 45
MIN_CELLS = 100
MAX_PER_VARIABLE = 2
N_PAIRS = 12


def hdr(d, dx, dy, m=.90):
    z = np.sort(d.ravel())[::-1]
    idx = min(np.searchsorted(np.cumsum(z * dx * dy), m * np.sum(z * dx * dy)), len(z) - 1)
    return float(z[idx])


class Context:
    def __init__(self):
        self.model, self.D, self.b, self.vs, self.means, self.stds = load_model()
        lab = labels()
        d = read_long().merge(lab[["patient_id", "cluster", "risk"]], on="patient_id")
        near = d[d.t.between(*REF_WINDOW)]
        self.ref = np.asarray([near.loc[near.var_name.eq(v), "value"].median() for v in self.vs], np.float32)
        d["bin"] = np.floor(d.t * 2) / 2
        self.q = (d.groupby(["patient_id", "cluster", "risk", "bin", "var_name"], observed=True)
                  .value.median().reset_index())

    def pairs(self, xv, yv):
        return (self.q[self.q.var_name.isin([xv, yv])]
                .pivot(index=["patient_id", "cluster", "risk", "bin"], columns="var_name", values="value")
                .dropna().reset_index())

    def latent(self, xr, yr, xi, yi):
        raw = np.tile(self.ref, (xr.size, 1))
        raw[:, xi], raw[:, yi] = xr.ravel(), yr.ravel()
        tgt = torch.tensor((raw - self.means) / self.stds, dtype=torch.float32)
        return torch.linalg.lstsq(self.D, (tgt - self.b).T).solution.T

    def derivative(self, cluster, z):
        with torch.no_grad():
            return self.model.ode_funcs[int(cluster)](torch.tensor(0.), z) @ self.D.T


def screen_plane(ctx, xv, yv):
    """Per-cluster SD-standardised field and 90 % density support on the screening grid."""
    xi, yi = ctx.vs.index(xv), ctx.vs.index(yv)
    dfx = ctx.pairs(xv, yv)
    lox, hix = np.quantile(dfx[xv], [.02, .98])
    loy, hiy = np.quantile(dfx[yv], [.02, .98])
    if hix <= lox or hiy <= loy:
        return None
    x = np.linspace(lox - .04 * (hix - lox), hix + .04 * (hix - lox), SCREEN_N)
    y = np.linspace(loy - .04 * (hiy - loy), hiy + .04 * (hiy - loy), SCREEN_N)
    X, Y = np.meshgrid(x, y)
    dx, dy = float(np.diff(x).mean()), float(np.diff(y).mean())
    z = ctx.latent(X, Y, xi, yi)
    sx, sy = dfx[xv].std(ddof=0), dfx[yv].std(ddof=0)
    out = {}
    for cl in sorted(dfx.cluster.unique()):
        pts = dfx[dfx.cluster.eq(cl)][[xv, yv]].to_numpy().T
        if pts.shape[1] < 10:
            continue
        den = gaussian_kde(pts)(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
        der = ctx.derivative(cl, z)
        us = (der[:, xi].numpy() * ctx.stds[xi]).reshape(X.shape) / sx
        vs = (der[:, yi].numpy() * ctx.stds[yi]).reshape(X.shape) / sy
        out[int(cl)] = dict(us=us, vs=vs, speed=np.hypot(us, vs), supp=den >= hdr(den, dx, dy, .90))
    return out


def divergence(f):
    cos_vals, cells = [], []
    for a, c in combinations(sorted(f), 2):
        A, C = f[a], f[c]
        denom = A["speed"] * C["speed"]
        valid = A["supp"] & C["supp"] & (denom > 1e-10)
        cells.append(int(valid.sum()))
        if not valid.any():
            cos_vals.append(np.nan)
            continue
        cosine = (A["us"] * C["us"] + A["vs"] * C["vs"]) / np.where(denom > 1e-10, denom, np.nan)
        w = np.minimum(A["speed"], C["speed"])
        cos_vals.append(float(np.nansum((1 - cosine[valid]) * w[valid]) / np.nansum(w[valid])))
    return float(np.nanmean(cos_vals)), (min(cells) if cells else 0)


def select(table):
    rel = table[table.min_pair_grid_cells >= MIN_CELLS].sort_values("score", ascending=False)
    picked, used = [], Counter()
    for _, r in rel.iterrows():
        if used[r.x_variable] >= MAX_PER_VARIABLE or used[r.y_variable] >= MAX_PER_VARIABLE:
            continue
        picked.append((r.x_variable, r.y_variable))
        used[r.x_variable] += 1
        used[r.y_variable] += 1
        if len(picked) == N_PAIRS:
            break
    return picked, len(rel)


def to_plot(v, a):
    a = np.asarray(a, float)
    return np.log10(np.clip(a, 0.1, None)) if v in LOG_VARS else a


def from_plot(v, a):
    return 10 ** a if v in LOG_VARS else a


def plane(ctx, xv, yv):
    """Field, density and 50 %/90 % density thresholds of each phenotype on the display grid."""
    xi, yi = ctx.vs.index(xv), ctx.vs.index(yv)
    dfx = ctx.pairs(xv, yv)
    px, py = to_plot(xv, dfx[xv]), to_plot(yv, dfx[yv])
    lox, hix = np.quantile(px, [.02, .98])
    loy, hiy = np.quantile(py, [.02, .98])
    xs = np.linspace(lox - .04 * (hix - lox), hix + .04 * (hix - lox), GRID_N)
    ys = np.linspace(loy - .04 * (hiy - loy), hiy + .04 * (hiy - loy), GRID_N)
    XX, YY = np.meshgrid(xs, ys)
    xr, yr = from_plot(xv, XX), from_plot(yv, YY)
    z = ctx.latent(xr, yr, xi, yi)
    sx, sy = float(np.std(px)), float(np.std(py))                      # display coordinates
    rsx, rsy = float(dfx[xv].std(ddof=0)), float(dfx[yv].std(ddof=0))  # raw units
    dx, dy = float(np.diff(xs).mean()), float(np.diff(ys).mean())
    out = {"xs": xs, "ys": ys, "cl": {}}
    for r in (0, 1, 2):
        cl = int(dfx.loc[dfx.risk == r, "cluster"].iloc[0])
        sel = (dfx.risk == r).to_numpy()
        den = gaussian_kde(np.vstack([px[sel], py[sel]]))(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
        der = ctx.derivative(cl, z)
        u = (der[:, xi].numpy() * ctx.stds[xi]).reshape(XX.shape)         # raw units per year
        v = (der[:, yi].numpy() * ctx.stds[yi]).reshape(XX.shape)
        speed = np.hypot(u / rsx, v / rsy)                                 # SD of the raw variable per year
        if xv in LOG_VARS:
            u = u / (xr * np.log(10))
        if yv in LOG_VARS:
            v = v / (yr * np.log(10))
        t90 = hdr(den, dx, dy, .90)
        out["cl"][r] = dict(u=u, v=v, den=den, t50=hdr(den, dx, dy, .50), t90=t90, supp=den >= t90, speed=speed,
                            angle=np.arctan2(v / sy, u / sx))
    return out


def main():
    FIELDS.mkdir(parents=True, exist_ok=True)
    ctx = Context()
    rows = []
    for xv, yv in combinations(VARIABLES, 2):
        f = screen_plane(ctx, xv, yv)
        if f is None or len(f) < 3:
            continue
        score, cells = divergence(f)
        rows.append({"x_variable": xv, "y_variable": yv, "score": score, "min_pair_grid_cells": cells})
    table = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    picked, n_eligible = select(table)
    table["selected"] = [(x, y) in picked for x, y in zip(table.x_variable, table.y_variable)]
    table.to_csv(FIELDS / "field_pair_screen.csv", index=False, encoding="utf-8-sig")
    print(f"{len(table)} planes screened, {n_eligible} eligible; selected: {picked}")

    score = {(r.x_variable, r.y_variable): r.score for r in table.itertuples()}
    arrays, meta = {}, []
    for i, (xv, yv) in enumerate(picked):
        P = plane(ctx, xv, yv)
        vmax = float(np.nanquantile(np.concatenate([P["cl"][r]["speed"][P["cl"][r]["supp"]].ravel()
                                                    for r in (0, 1, 2)]), .95))
        arrays[f"p{i}_xs"], arrays[f"p{i}_ys"] = P["xs"], P["ys"]
        for r in (0, 1, 2):
            c = P["cl"][r]
            for key in ("u", "v", "den", "speed", "angle"):
                arrays[f"p{i}_r{r}_{key}"] = c[key]
            arrays[f"p{i}_r{r}_thr"] = np.array([c["t50"], c["t90"]])
        meta.append(dict(index=i, x=xv, y=yv, score=float(score[(xv, yv)]), vmax=vmax,
                         x_log=xv in LOG_VARS, y_log=yv in LOG_VARS))
    np.savez_compressed(FIELDS / "field_planes12.npz", **arrays)
    (FIELDS / "field_planes12_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
