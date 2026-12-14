"""Model input table for the colorectal cancer cohort.

1. Remove values above physiological or assay ceilings (data-entry and unit errors) from the raw laboratory table,
   before any window or cohort selection          -> data/crc/long_cleaned.csv
2. Move every measurement from the year before surgery to the day of surgery, so that each variable has one
   pre-operative value at t = 0 (run_clustering.py averages values of the same patient, day and variable)
                                                    -> data/crc/long_preop0.csv
Counts of removed values by variable go to results/crc/data_cleaning.json.
Usage: python experiments/colorectal_cancer/prepare_data.py
"""
import json

import pandas as pd

from common import ID, LONG, LONG_CLEANED, MEASURE_DATE, RAW_LONG, RESULTS, SURGERY_DATE, SURV

CEILING = {
    "红细胞": 10.0,           # red blood cell count, 10^12/L
    "尿素": 50.0,             # urea, mmol/L
    "白球比": 10.0,           # albumin/globulin ratio
    "平均血小板体积": 30.0,   # mean platelet volume, fL
    "CEA": 10000.0,           # tumour markers: beyond any reported assay range
    "CA242": 10000.0,
    "CA125": 10000.0,
}


def clean() -> dict:
    df = pd.read_csv(RAW_LONG, low_memory=False)
    keep = pd.Series(True, index=df.index)
    removed = {}
    for var, ceiling in CEILING.items():
        bad = (df.var_name == var) & (df.value > ceiling)
        removed[var] = int(bad.sum())
        keep &= ~bad
    LONG_CLEANED.parent.mkdir(parents=True, exist_ok=True)
    df.loc[keep].to_csv(LONG_CLEANED, index=False)
    return {"rows_before": len(df), "rows_after": int(keep.sum()), "removed_by_variable": removed}


def move_preoperative() -> int:
    long = pd.read_csv(LONG_CLEANED, low_memory=False)
    surv = pd.read_csv(SURV, low_memory=False)
    long[ID] = long[ID].astype(str).str.strip()
    surv[ID] = surv[ID].astype(str).str.strip()
    surgery = pd.to_datetime(surv.set_index(ID)[SURGERY_DATE], errors="coerce")
    sdate = long[ID].map(surgery)
    t = (pd.to_datetime(long[MEASURE_DATE], errors="coerce") - sdate).dt.days / 365.0
    pre = (t >= -1.0) & (t < 0)
    long.loc[pre, MEASURE_DATE] = sdate[pre].dt.strftime("%Y-%m-%d")
    long.to_csv(LONG, index=False)
    return int(pre.sum())


if __name__ == "__main__":
    report = clean()
    report["rows_moved_to_surgery_day"] = move_preoperative()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "data_cleaning.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
