"""Raw official SOFA scores of the SOFA comparison cohort and the last observed SOFA (Fig. 3f,g, Supplementary Note 2).

  raw_sofa_long_irregular.csv   every rolling 24-h SOFA score ending between t0 - 24 h and t0 + 48 h (input of LCMM)
  last_observed_sofa_72h.csv    the last of these scores per patient
Usage: python experiments/mimic_iv/sofa_trajectories.py
"""
import duckdb
import pandas as pd

from common import SOFA, SOFA_DB

d = pd.read_csv(SOFA / "analysis_cohort.csv")
ids = SOFA / "ids.csv"
d[["subject_id", "stay_id", "t0"]].to_csv(ids, index=False)
con = duckdb.connect(str(SOFA_DB), read_only=True)
raw = con.execute(f"""
    SELECT i.subject_id, i.stay_id,
      date_diff('second', cast(i.t0 AS timestamp), s.endtime) / 3600.0 AS t_hour,
      s.endtime, s.sofa_24hours AS sofa
    FROM read_csv_auto('{ids}', header=true) i JOIN mimiciv_derived.sofa s USING (stay_id)
    WHERE s.endtime >= cast(i.t0 AS timestamp) - interval '24 hours'
      AND s.endtime <= cast(i.t0 AS timestamp) + interval '48 hours'
    ORDER BY i.subject_id, s.endtime
    """).fetchdf()
con.close()
ids.unlink()
raw.to_csv(SOFA / "raw_sofa_long_irregular.csv", index=False)
last = (raw.sort_values(["subject_id", "endtime"]).groupby("subject_id").tail(1)
        .rename(columns={"sofa": "last_observed_sofa_72h", "t_hour": "last_sofa_hour"}))
last = d[["subject_id", "event", "duration"]].merge(last[["subject_id", "last_observed_sofa_72h", "last_sofa_hour"]],
                                                    on="subject_id", how="inner")
last.to_csv(SOFA / "last_observed_sofa_72h.csv", index=False)
print({"patients_with_sofa": int(raw.subject_id.nunique()), "rows": len(raw), "last_sofa_n": len(last)})
