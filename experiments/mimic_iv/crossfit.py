"""Fivefold cross-fitting of NODE-TC for the comparison with SOFA (Fig. 3f,g).

The SOFA comparison cohort is split into five folds (stratified by the outcome). For fold f, NODE-TC (K = 4, settings
of run_clustering.py) is fitted to the modeling cohort without the fold-f patients, and the fitted model assigns the
fold-f patients. Writes folds.csv and fold_<f>/{fit,test}/ to results/mimic_iv/crossfit.
Usage: python experiments/mimic_iv/crossfit.py [--folds 1 2 3 4 5] [--device cuda]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import COHORT, CROSSFIT, FOLD_SEED, SOFA

HERE = Path(__file__).resolve().parent

def make_folds() -> pd.DataFrame:
    sofa = pd.read_csv(SOFA / "analysis_cohort.csv")
    folds = sofa[["subject_id"]].copy()
    split = StratifiedKFold(5, shuffle=True, random_state=FOLD_SEED).split(sofa, sofa.event)
    for f, (_, test) in enumerate(split, 1):
        folds.loc[folds.index[test], "fold"] = f
    folds["fold"] = folds.fold.astype(int)
    return folds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--device", default=None)
    a = p.parse_args()
    device = ["--device", a.device] if a.device else []
    cohort = pd.read_parquet(COHORT).drop_duplicates("subject_id")
    folds = make_folds()
    CROSSFIT.mkdir(parents=True, exist_ok=True)
    folds.to_csv(CROSSFIT / "folds.csv", index=False)
    for f in a.folds:
        out = CROSSFIT / f"fold_{f}"
        out.mkdir(exist_ok=True)
        held = set(folds.subject_id[folds.fold.eq(f)])
        cohort[~cohort.subject_id.isin(held)].to_parquet(out / "train_cohort.parquet", index=False)
        cohort[cohort.subject_id.isin(held)].to_parquet(out / "test_cohort.parquet", index=False)
        subprocess.run([sys.executable, str(HERE / "run_clustering.py"), "--num-clusters", "4",
                        "--cohort", str(out / "train_cohort.parquet"), "--output-dir", str(out / "fit")] + device,
                       check=True)
        subprocess.run([sys.executable, str(HERE / "assign_clusters.py"), "--fit-dir", str(out / "fit"),
                        "--cohort", str(out / "test_cohort.parquet"), "--output-dir", str(out / "test")] + device,
                       check=True)


if __name__ == "__main__":
    main()
