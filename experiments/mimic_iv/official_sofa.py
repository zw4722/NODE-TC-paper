"""Official SOFA scores of the cohort (MIT-LCP mimic-code DuckDB concepts) and the baseline SOFA.

The concept SQL of mimic-code (mimic-iv/concepts_duckdb) is run unchanged on views of the raw MIMIC-IV tables that are
restricted to the cohort stays. Baseline SOFA = worst rolling 24-h SOFA ending in the 24 h before t0.
Writes official_sofa_cohort.duckdb (mimiciv_derived.sofa) and baseline_sofa_official_preT0.csv to data/mimic_iv/sofa.
Usage: python experiments/mimic_iv/official_sofa.py --mimic-root /path/to/mimic-iv-3.1 --mimic-code /path/to/mimic-code
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from common import BASELINE_SOFA, COHORT_DIR, SOFA_DB


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic-root", type=Path, required=True)
    p.add_argument("--mimic-code", type=Path, required=True, help="Checkout of github.com/MIT-LCP/mimic-code")
    p.add_argument("--cohort", type=Path, default=COHORT_DIR / "cohort_primary_clean.parquet")
    a = p.parse_args()
    RAW, COHORT, CODE = a.mimic_root, a.cohort, a.mimic_code / "mimic-iv" / "concepts_duckdb"
    SOFA_DB.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(SOFA_DB))
    con.execute("SET threads TO 24")
    for schema in ("mimiciv_icu", "mimiciv_hosp", "mimiciv_derived", "study"):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")

    con.execute(
        f"CREATE OR REPLACE TABLE study.cohort AS "
        f"SELECT * FROM read_parquet('{COHORT}')"
    )
    # Keep the official SQL unmodified, but expose only the study stays from
    # read-only raw CSV.GZ files; this makes the concept chain feasible.
    source = {
        "mimiciv_icu.icustays": RAW / "icu/icustays.csv.gz",
        "mimiciv_icu.chartevents": RAW / "icu/chartevents.csv.gz",
        "mimiciv_icu.inputevents": RAW / "icu/inputevents.csv.gz",
        "mimiciv_icu.outputevents": RAW / "icu/outputevents.csv.gz",
        "mimiciv_icu.procedureevents": RAW / "icu/procedureevents.csv.gz",
        "mimiciv_hosp.labevents": RAW / "hosp/labevents.csv.gz",
    }
    for name, path in source.items():
        key = "hadm_id" if name.endswith("labevents") else "stay_id"
        con.execute(
            f"CREATE OR REPLACE VIEW {name} AS "
            f"SELECT * FROM read_csv_auto('{path}', ignore_errors=true) "
            f"WHERE {key} IN (SELECT {key} FROM study.cohort)"
        )

    ordered = [
        "demographics/icustay_times.sql",
        "demographics/weight_durations.sql",
        "demographics/icustay_hourly.sql",
        "measurement/bg.sql",
        "measurement/vitalsign.sql",
        "measurement/gcs.sql",
        "measurement/urine_output.sql",
        "measurement/urine_output_rate.sql",
        "medication/epinephrine.sql",
        "medication/norepinephrine.sql",
        "medication/dopamine.sql",
        "medication/dobutamine.sql",
        "measurement/oxygen_delivery.sql",
        "measurement/ventilator_setting.sql",
        "treatment/ventilation.sql",
        "measurement/chemistry.sql",
        "measurement/enzyme.sql",
        "measurement/complete_blood_count.sql",
        "score/sofa.sql",
    ]
    for relative in ordered:
        print("running", relative, flush=True)
        con.execute((CODE / relative).read_text())

    # Primary definition: worst official rolling-24-hour SOFA observed in the
    # strictly pre-index window.  A last-observation variant is retained.
    con.execute(
        """
        CREATE OR REPLACE TABLE study.baseline_sofa AS
        WITH eligible AS (
          SELECT c.subject_id, c.hadm_id, c.stay_id, c.t0,
                 s.endtime, s.sofa_24hours,
                 s.respiration_24hours, s.coagulation_24hours,
                 s.liver_24hours, s.cardiovascular_24hours,
                 s.cns_24hours, s.renal_24hours,
                 row_number() over (
                   partition by c.stay_id order by s.sofa_24hours desc, s.endtime desc
                 ) as worst_rank,
                 row_number() over (
                   partition by c.stay_id order by s.endtime desc
                 ) as last_rank
          FROM study.cohort c
          LEFT JOIN mimiciv_derived.sofa s
            ON c.stay_id=s.stay_id
           AND s.endtime > c.t0 - INTERVAL '24 hours'
           AND s.endtime <= c.t0
        )
        SELECT w.subject_id, w.hadm_id, w.stay_id, w.t0,
               w.sofa_24hours AS baseline_sofa_worst24h,
               w.respiration_24hours, w.coagulation_24hours, w.liver_24hours,
               w.cardiovascular_24hours, w.cns_24hours, w.renal_24hours,
               l.sofa_24hours AS baseline_sofa_last_pre_t0,
               w.endtime AS worst_sofa_time, l.endtime AS last_sofa_time
        FROM eligible w
        LEFT JOIN eligible l ON w.stay_id=l.stay_id AND l.last_rank=1
        WHERE w.worst_rank=1
        """
    )
    con.execute(
        f"COPY study.baseline_sofa TO '{BASELINE_SOFA}' (HEADER, DELIMITER ',')"
    )
    print(con.execute("SELECT count(*) n, count(baseline_sofa_worst24h) complete, avg(baseline_sofa_worst24h) mean_sofa FROM study.baseline_sofa").fetchdf().to_string(index=False), flush=True)
    con.close()


if __name__ == "__main__":
    main()
