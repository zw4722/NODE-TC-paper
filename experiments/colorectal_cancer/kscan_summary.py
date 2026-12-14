"""K table of the colorectal cancer fits, K = 2-6 (Fig. 4a, Extended Data Fig. 2).

Collects information_criteria.csv of each fit and prints the crossing of the min-max normalised log-likelihood and
smallest-cluster-share curves.
Usage: python experiments/colorectal_cancer/kscan_summary.py  -> results/crc/kscan/k_selection.csv
"""
import pandas as pd

from common import KSCAN

t = pd.concat([pd.read_csv(KSCAN / f"k{k}" / "information_criteria.csv") for k in range(2, 7)], ignore_index=True)
t.to_csv(KSCAN / "k_selection.csv", index=False)
ll, pc, kv = t.log_likelihood.to_numpy(), t.min_cluster_fraction.to_numpy(), t.num_clusters.to_numpy()
d = (ll - ll.min()) / (ll.max() - ll.min()) - (pc - pc.min()) / (pc.max() - pc.min())
cross = [kv[i] + d[i] / (d[i] - d[i + 1]) for i in range(len(kv) - 1) if d[i] * d[i + 1] < 0]
print(t.to_string(index=False))
print("crossing K* =", [round(c, 3) for c in cross])
