"""Official Charlson comorbidity flags for the admissions of the MIMIC-IV cohort (Supplementary Note 2).

Runs demographics/age.sql and comorbidity/charlson.sql of the MIT-LCP mimic-code repository (concepts_duckdb)
unchanged in an in-memory DuckDB, on the hosp tables restricted to the cohort admissions.
Usage: python experiments/mimic_iv/charlson_flags.py --mimic-root /path/to/mimic-iv-3.1 --mimic-code /path/to/mimic-code
Output: data/mimic_iv/charlson_flags.csv (read by supplementary_note2.py)
"""
import argparse
from pathlib import Path

import duckdb
import pandas as pd

from common import CHARLSON, COHORT

p = argparse.ArgumentParser()
p.add_argument("--mimic-root", type=Path, required=True)
p.add_argument("--mimic-code", type=Path, required=True)
p.add_argument("--cohort", type=Path, default=COHORT)
p.add_argument("--out", type=Path, default=CHARLSON)
a = p.parse_args()

coh = pd.read_parquet(a.cohort, columns=["subject_id", "hadm_id"]).dropna().astype("int64").drop_duplicates()
con = duckdb.connect()
con.register("cohort_df", coh)
con.execute("CREATE SCHEMA mimiciv_hosp; CREATE SCHEMA mimiciv_derived; CREATE TABLE cohort AS SELECT * FROM cohort_df")
hosp = a.mimic_root / "hosp"
for table, key in (("diagnoses_icd", "hadm_id"), ("admissions", "hadm_id"), ("patients", "subject_id")):
    con.execute(f"CREATE VIEW mimiciv_hosp.{table} AS SELECT * FROM read_csv_auto('{hosp / (table + '.csv.gz')}', ignore_errors=true) "
                f"WHERE {key} IN (SELECT {key} FROM cohort)")
sql = a.mimic_code / "mimic-iv/concepts_duckdb"
con.execute((sql / "demographics/age.sql").read_text())
con.execute((sql / "comorbidity/charlson.sql").read_text())
char = con.execute("SELECT * FROM mimiciv_derived.charlson").fetchdf()
a.out.parent.mkdir(parents=True, exist_ok=True)
char.to_csv(a.out, index=False)
print(len(char), "admissions ->", a.out)
