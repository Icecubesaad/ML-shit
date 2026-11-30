"""Numerical reconciliation for the final publication audit. Reads artifacts only."""
import json
import math
import re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "artifacts/logs"
FR = ROOT / "reports/final_round"
V2 = ROOT / "reports/real_hair_validation/v2"
out = {}

# 1. Detector counts from frozen v2 manifest
h = pd.read_csv(FR / "hair_screening_v2.csv")
out["detector"] = {s: {"n": int(g.shape[0]), "present": int(g["hair_present"].sum()),
                       "pct": round(float(g["hair_present"].mean())*100, 4)}
                   for s, g in h.groupby("split")}
out["detector"]["all"] = {"n": int(len(h)), "present": int(h["hair_present"].sum()),
                          "pct": round(float(h["hair_present"].mean())*100, 4)}

# 1b. Overlap of the 400 synthetic-pair photographs with the hair-present test subset
syn = pd.read_csv(FR / "synthetic_pairs_v2.csv")
hp = set(h.loc[(h["split"] == "test") & h["hair_present"], "image_id"])
sp = set(syn["image_id"])
out["synthetic_hair_overlap"] = {
    "synthetic_pairs": int(len(syn)), "synthetic_photos": int(len(sp)),
    "hair_present_test": int(len(hp)), "overlap": int(len(hp & sp)),
    "pct_of_synthetic_photos": round(100 * len(hp & sp) / len(sp), 2),
    "pct_of_hair_present_test": round(100 * len(hp & sp) / len(hp), 2),
}

# 1c. Random-patch baseline: computed per image in model_frame_v2 (geometry-matched)
xs = pd.read_csv(LOGS / "xai_v2_analysis" / "xai_arm_summary_test.csv")
xr = xs[(xs["metric"] == "recall") & (xs["frame"] == "as is") &
        (xs["method"] == "attention rollout")]
out["random_patch_v2"] = {r["arm"]: float(r["baseline_rand_patch"]) for _, r in xr.iterrows()}
pi = pd.read_csv(LOGS / "xai_v2" / "xai_A_seed42_test.csv")
out["random_patch_v2"]["frame"] = str(pi["frame"].iloc[0])

# 1d. Off-centre rollout versus the shifted-Gaussian control (descriptive only)
xs2 = pd.read_csv(V2 / "phase6_xai_summary_v2.csv")
ro = xs2[(xs2["frame"] == "off_centre") & (xs2["method"] == "rollout") &
         (xs2["metric"] == "recall")]
out["rollout_offcentre_vs_shiftgauss"] = {
    r["arm"]: {"recall": float(r["mean"]), "gauss": float(r["baseline_gauss"]),
               "delta": float(r["mean"] - r["baseline_gauss"])} for _, r in ro.iterrows()
}

# 2. Matched DERMAHAIR set: released 704 names, Cv2 restricted to those names.
rep = pd.read_csv(LOGS / "dermahair_repro_pairs.csv")
rel = rep[rep["setting"] == "full_2000_bf16"][["cls", "name", "psnr_up", "ssim_up"]].dropna()
rel_names = set(rel["name"])
cv2 = pd.read_csv(FR / "cv2_dermahair_704.csv")
# 3 pairs have pixel-identical hairy and clean references (infinite floor PSNR) and
# are excluded from every released-checkpoint mean. Exclude exactly the same IDs here.
floor = rep[rep["setting"] == "hairy_input_floor"]
excluded = set(floor.loc[~np.isfinite(floor["psnr_up"]), "name"])
cv2m = cv2[~cv2["name"].isin(excluded)]
relm = rel[~rel["name"].isin(excluded)]
assert len(cv2m) == len(relm) == 704
out["dermahair_matched"] = {"released_n": len(relm), "cv2_n_raw": len(cv2), "cv2_n_matched": len(cv2m),
                            "excluded_names": sorted(excluded),
                            "released_psnr": float(relm["psnr_up"].mean()),
                            "released_ssim": float(relm["ssim_up"].mean()),
                            "cv2_psnr_matched": float(cv2m["psnr_up"].mean()),
                            "cv2_ssim_matched": float(cv2m["ssim_up"].mean())}
out["dermahair_matched"]["psnr_delta_cv2_minus_released"] = out["dermahair_matched"]["cv2_psnr_matched"] - out["dermahair_matched"]["released_psnr"]
cv2m.to_csv(FR / "cv2_dermahair_matched704.csv", index=False)

# Extra inference-only evidence generated for this revision (validation only)
gcs = FR / "gradcam_cause_summary.json"
if gcs.exists():
    out["gradcam_cause"] = json.loads(gcs.read_text())
f6 = FR / "fig6_summary.json"
if f6.exists():
    q = json.loads(f6.read_text())
    out["fig6"] = {k: q[k] for k in ("n", "selection_seed", "pool_hair_present_val")}

# 3. Eight-seed A* comparisons
s8 = pd.read_csv(V2 / "phase6_statistical_comparisons_v2_8seed.csv")
rows=[]
for sub in ("full","hair_present"):
    for comp in ("A-Astar","Cv2-Astar"):
        r=s8[(s8["subset"]==sub)&(s8["comparison"]==comp)]
        if not r.empty:
            q=r.iloc[0]; rows.append({"subset":sub,"comparison":comp,
                 "difference":float(q["difference"]),"ci_low":float(q["ci_low"]),
                 "ci_high":float(q["ci_high"]),"p_raw":float(q["p_raw"]),"p_holm":float(q["p_holm"])})
out["astar_8seed"]=rows

# 4. A drift from stats
s3=pd.read_csv(V2/"phase6_statistical_comparisons_v2.csv")
def am(df,arm):
    v=[]
    for _,r in df[df['subset']=='full'].iterrows():
        if r['comparison'].startswith(arm+'-') and r['comparison'].split('-')[1]!='Astar':
            v.append(float(r['arm_a_mean']))
        elif r['comparison'].endswith('-'+arm) and r['comparison'].split('-')[0]!='Astar':
            v.append(float(r['arm_b_mean']))
    return float(np.mean(v)) if v else float('nan')
out["a_drift"]={"v2_3seed":am(s3,"A"),"v2_8seed":am(s8,"A"),"v1_8seed":0.741,"v1_sd":0.024}

# 5. External real-hair validation
ms=pd.read_csv(ROOT/"reports/real_hair_validation/method_summary.csv")
out["external"]=ms.set_index("method").to_dict("index")
bt=pd.read_csv(ROOT/"reports/real_hair_validation/base_vs_finetuned_comparison.csv")
out["external_paired"]=bt.set_index("metric").to_dict("index")
for _q in out["external_paired"].values():
    _m = re.search(r"(\d+)\s*reps", _q["test"])
    _reps = int(_m.group(1)) if _m else 5000
    _floor = 2.0 / (_reps + 1)
    _q["replicates"] = _reps
    _q["p_floor"] = _floor
    _q["holm_display"] = f"<{math.ceil(_floor * 10000) / 10000:.4f}"

# 6. run registry GPU-hours/cost
rr=LOGS/"run_registry.jsonl"
if rr.exists():
    import collections
    recs=[json.loads(l) for l in rr.read_text().splitlines() if l.strip()]
    out["run_registry_n"]=len(recs)
    sec=collections.defaultdict(float)
    for r in recs:
        sec[r.get("gpu","none")]+=float(r.get("seconds") or 0)
    out["gpu_seconds"]=dict(sec)
    a80 = sec["NVIDIA A100-SXM4-80GB"] + sec["A100-80GB"]
    a40 = sec["NVIDIA A100-SXM4-40GB"] + sec["A100-40GB"]
    other = sec["NVIDIA A10"]
    unspecified = sec["cuda"]
    out["gpu_hours"] = {"A100-80GB": a80/3600, "A100-40GB": a40/3600,
                        "A10": other/3600, "unspecified_cuda": unspecified/3600,
                        "all_gpu_labelled": (a80+a40+other+unspecified)/3600}
    out["gpu_cost_usd_estimated"] = {"A100-80GB": a80*0.000694,
                                     "A100-40GB": a40*0.000583,
                                     "priced_total": a80*0.000694 + a40*0.000583,
                                     "unpriced_gpu_hours": (other+unspecified)/3600}

(LOGS/"final_reconciliation.json").write_text(json.dumps(out,indent=2,default=float))
print(json.dumps(out,indent=2,default=float))
