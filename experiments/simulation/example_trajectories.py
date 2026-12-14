"""Noise-free example trajectories of the critical-transition scenario (Fig. 2a,b).

1,000 individuals, K = 5 clusters, 100 equally spaced visits on [0, 10], no noise or missing visits, seed 1101.
Usage (from the repository root): PYTHONPATH=src python experiments/simulation/example_trajectories.py
Output: results/simulation/example_trajectories.csv.gz (latent state z, risk load r and the first three variables)
and results/simulation/example_info.json (cluster labels and fold thresholds r_c).
"""
import json
import warnings
from pathlib import Path

import pandas as pd

from node_tc.simulate import tipping

warnings.filterwarnings("ignore")
OUT = Path("results/simulation")
OUT.mkdir(parents=True, exist_ok=True)
ds, pool = tipping.simulate(num_patients=1000, num_clusters=5, obs_dim=10, static_dim=3, num_time_interval=(101, 102),
                            missing_rate=0.0, noise_std=0.0, seed=1101)
rows = []
for s in ds.samples:
    for j in range(len(s.t_)):
        rows.append(dict(id=s.id, k=s.true_cluster, t=s.t_[j], z=s.latent_[j, 0], r=s.latent_[j, 1],
                         **{f"x{d}": s.obs_[j, d] for d in range(3)}))
pd.DataFrame(rows).to_csv(OUT / "example_trajectories.csv.gz", index=False)
(OUT / "example_info.json").write_text(json.dumps(dict(labels=[p.label for p in pool], r_c=pool.info["r_c"])))
print([p.label for p in pool], [round(v, 2) for v in pool.info["r_c"]])
