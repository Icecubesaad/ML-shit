"""CPU-side statistics for the final manuscript. All values from existing artifacts."""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "reports/real_hair_validation/v2"
FR = ROOT / "reports/final_round"
LOGS = ROOT / "artifacts/logs"
OUT = {}
rng = np.random.default_rng(20261201)

# 1. Image-quality bootstrap unit and minimum detectable difference
q = pd.read_csv(V2 / "phase6_h1_quality_v2.csv")
OUT["image_quality_bootstrap"] = {
    "unit": str(q["test"].iloc[0]), "n_groups": int(q["n_groups"].iloc[0]),
    "n_images": int(q["n_images"].iloc[0]),
    "mdd_80pct_by_contrast": {r["comparison"] + "_" + r["subset"]: float(r["mdd_80pct"])
                              for _, r in q.iterrows()},
}
pd.DataFrame([{"subset": r["subset"], "comparison": r["comparison"],
               "family": r["family"], "difference": r["difference"],
               "ci_low": r["ci_low"], "ci_high": r["ci_high"],
               "p_raw": r["p_raw"], "p_holm": r["p_holm"],
               "bootstrap_unit": r["test"]} for _, r in q.iterrows()]).to_csv(
    FR / "h1_contrast_table.csv", index=False)

# 2. Hair-present test subset power (7.3% rate, 109 images)
hp = 109
OUT["power_note"] = {"hair_present_test_images": hp, "full_test_images": 1502,
                     "fraction_different": round(hp / 1502, 4),
                     "caution": "The 109-image subset is detector-defined and much smaller; MDD cannot be smaller than on the full test."}

# 3. Lesion-masking paired differences between arms
w5 = pd.read_csv(FR / "w5_xai_test.csv")
sp = pd.read_csv(ROOT / "reports/real_hair_validation/v2/splits.csv") if (
    ROOT / "reports/real_hair_validation/v2/splits.csv").exists() else None
spl = pd.read_csv(ROOT / "reports/final_round/hair_screening_v2.csv")[["image_id", "group_id"]]
w5 = w5.merge(spl, on="image_id", how="left")
assert w5["group_id"].notna().all()
piv = w5.pivot_table(index=["image_id", "group_id"], columns="arm",
                     values="lesion_mask_confidence_drop").reset_index()
groups = [np.asarray(g.index) for _, g in piv.groupby("group_id")]
rows = []
for a, b in (("A", "B"), ("A", "Astar"), ("A", "Cv2"), ("B", "Cv2")):
    x = (piv[a] - piv[b]).to_numpy()
    draws = np.array([x[np.concatenate([groups[j] for j in rr])].mean()
                      for rr in rng.integers(0, len(groups), size=(10000, len(groups)))])
    rows.append({"comparison": f"{a}-{b}", "mean": float(x.mean()),
                 "ci_low": float(np.percentile(draws, 2.5)),
                 "ci_high": float(np.percentile(draws, 97.5))})
lm = pd.DataFrame(rows)
lm.to_csv(FR / "lesion_masking_paired.csv", index=False)
OUT["lesion_masking_paired"] = rows

# 4. Off-centre rollout / patch-grid versus shifted Gaussian, with existing CIs
xs = pd.read_csv(LOGS / "xai_v2_analysis" / "xai_arm_summary_test.csv")
oc = xs[(xs["frame"] == "off-centre (shifted up to 30%)") &
        (xs["metric"] == "recall")].copy()
oc = oc[oc["method"].isin(["attention rollout", "Grad-CAM, patch grid (sensitivity)"])]
cols = ["arm", "method", "mean", "baseline_gauss", "minus_gauss",
        "minus_gauss_ci_low", "minus_gauss_ci_high"]
oc[cols].to_csv(FR / "offcentre_table.csv", index=False)
OUT["offcentre_rows"] = oc[cols].to_dict("records")

# 5. Eight-seed per-class means and SDs
c8 = pd.read_csv(V2 / "phase6_classification_v2_8seed.csv")
classes = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
recs = []
for arm, g in c8.groupby("arm"):
    for c in classes:
        recs.append({"arm": arm, "class": c, "n_seeds": g["seed"].nunique(),
                     "f1_mean": float(g[f"{c}_f1"].mean()), "f1_sd": float(g[f"{c}_f1"].std()),
                     "recall_mean": float(g[f"{c}_recall"].mean()),
                     "auc_mean": float(g[f"{c}_auc"].mean())})
pc = pd.DataFrame(recs)
pc.to_csv(FR / "per_class_8seed.csv", index=False)
OUT["per_class_8seed"] = pc.to_dict("records")

# 6. ViT stopping epoch and LR fraction at stopping
metas = list((ROOT / "artifacts/checkpoints_meta").glob("*train_result.json"))
epochs = [json.loads(f.read_text())["epochs_run"] for f in metas]
med = int(np.median(epochs))
cfg = json.loads((ROOT / "configs/vit.json").read_text())
warm, total = cfg["warmup_epochs"], cfg["epochs"]
progress = (med - warm) / (total - warm)
frac = 0.5 * (1 + math.cos(math.pi * progress))
OUT["training_schedule"] = {"n_result_files": len(epochs), "epochs": epochs,
                            "median_epoch": med, "peak_lr": cfg["lr"],
                            "lr_fraction_at_median_stop": float(frac),
                            "lr_at_median_stop": float(cfg["lr"] * frac),
                            "optimizer_from_code": "torch.optim.AdamW"}

# 7. Synthetic-pair selection and contamination from the frozen manifest
syn = pd.read_csv(FR / "synthetic_pairs_v2.csv")
scr = pd.read_csv(FR / "hair_screening_v2.csv")
hpids = set(scr[(scr["split"] == "test") & scr["hair_present"]]["image_id"])
OUT["synthetic_pair_selection"] = {"n_photos": int(syn["image_id"].nunique()),
                                   "selection": "numpy default_rng(20261117).choice on the frozen test split; two fixed renderers per photo",
                                   "n_detector_hair_present_photos": len(set(syn["image_id"]) & hpids)}
_w5s = json.loads((FR / "w5_summary_test.json").read_text())
OUT["masking_test_selection"] = {"n_test_images": int(_w5s["n"] // len(_w5s["arms"])),
                                 "selection": "first 200 test rows of mask_manifest_x1.csv with status=ok",
                                 "seeds": "42;123;2026"}

# 8. Detector operating-point evidence
det = pd.read_csv(FR / "hair_detector_heldout_metrics.csv")
OUT["detector_heldout"] = det.set_index("detector").to_dict("index")
tune = json.loads((FR / "detector_retune.json").read_text())
OUT["detector_grid"] = {"n_grid": tune["n_grid"], "constraint": tune["constraint"],
                        "objective": "maximise tuning pixel Dice subject to balanced accuracy >= 0.6",
                        "chosen": tune["config"], "top5": tune["top5"]}

(LOGS / "final_stats.json").write_text(json.dumps(OUT, indent=2, default=float))
print(json.dumps({k: OUT[k] for k in ("power_note", "training_schedule", "synthetic_pair_selection",
                                     "masking_test_selection")}, indent=2))
