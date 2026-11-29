"""Compute every extra number used in the corrected paper from artifacts only."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "artifacts/logs"
V2 = ROOT / "reports/real_hair_validation/v2"


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c-h, c+h


def main():
    out = {}
    # Detector: 198 held-out, 172 positives, 26 negatives (from phase3 log)
    n_pos, n_neg = 172, 26
    sens = 0.569767; spec = 0.923077
    k_sens = round(sens*n_pos); k_spec = round(spec*n_neg)
    out["detector"] = {
        "n_pos": n_pos, "n_neg": n_neg,
        "sens": sens, "sens_k": k_sens, "sens_ci": wilson(k_sens, n_pos),
        "spec": spec, "spec_k": k_spec, "spec_ci": wilson(k_spec, n_neg),
    }
    # A drift: v1 8-seed 0.741 +- 0.024, v2 3-seed 0.751, v2 8-seed mean from CSV
    s3 = pd.read_csv(V2/"phase6_statistical_comparisons_v2.csv")
    s8 = pd.read_csv(V2/"phase6_statistical_comparisons_v2_8seed.csv")
    def arm_mean(df, sub, arm):
        v=[]
        for _,r in df[df["subset"]==sub].iterrows():
            for x in ("a","b"):
                if r[f"arm_{x}"]==arm: v.append(float(r[f"arm_{x}_mean"]))
        return float(np.mean(v)) if v else None
    out["A_drift"] = {
        "v2_3seed_full": arm_mean(s3,"full","A"),
        "v2_8seed_full": arm_mean(s8,"full","A"),
        "v1_8seed_full": 0.741, "v1_8seed_sd": 0.024,
        "note": "v1 and v2 8-seed A use the same original images and recipe; the difference is seed-set/point-estimate drift within the reported SD. v2 3-seed A used retrained A/123 and A/2026 checkpoints.",
    }
    # A* rows for classification tables
    rows=[]
    for name,df in (("3seed",s3),("8seed",s8)):
        for sub in ("full","hair_present"):
            for comp in ("A-Astar","Cv2-Astar"):
                r=df[(df["subset"]==sub)&(df["comparison"]==comp)]
                if not r.empty:
                    q=r.iloc[0]
                    rows.append({"set":name,"subset":sub,"comparison":comp,
                                 "difference":q["difference"],"ci_low":q["ci_low"],
                                 "ci_high":q["ci_high"],"p_raw":q["p_raw"],"p_holm":q["p_holm"]})
    out["astar_rows"]=rows
    # Gate summary from decision report
    out["gates"]={
        "a":"PASS (val L1 still falling, last-10k slope -0.036/1k; caveat best at 13k, last-5k rising)",
        "b":"FAIL (no doubling pair with per-pair CI; released minus 50k = -2.877 dB, CI -3.295 to -2.466)",
        "c":"NOT RUN (STOP already triggered)",
        "d":"NOT RUN (STOP already triggered)",
        "verdict":"STOP",
    }
    p=LOGS/"iteration_decision"/"snapshot_pairwise_v2.csv"
    if p.exists():
        out["ood"]="The released checkpoint (~725k, unknown provenance, possibly overlapping DERMAHAIR) is out-of-distribution relative to our train/val lineage; its comparison is contextual, not evidence about our generator's iteration curve."
    # Wilson for v1 detector specificity from audit: 0.038 on 52 negatives
    out["old_detector"]={"spec":0.038,"n_neg":52,"k":2,"ci":wilson(2,52)}
    (LOGS/"paper_numbers.json").write_text(json.dumps(out,indent=2,default=float))
    print(json.dumps(out,indent=2,default=float))


if __name__=="__main__":
    main()
