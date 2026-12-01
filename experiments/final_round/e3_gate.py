"""E3: certify gate (b) from the existing fp32 per-pair snapshot outputs.

25k and 55k checkpoints are absent from the volume (recorded deviation); the
available fp32 snapshots are base50k, ft_v2(70k) and released(~725k). No new
GPU inference is required. All numbers come from artifacts.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "reports/iteration_decision"
OUT = ROOT / "reports/final_round"
R = 10000
SEED = 20261201

files = {"base50k": "curve_base50k_per_pair.csv",
         "ft_v2": "curve_ft_v2_per_pair.csv",
         "released": "curve_released_per_pair.csv"}
dfs = {k: pd.read_csv(D / f) for k, f in files.items()}
base = dfs["base50k"][["pair_id", "group_id"]].copy()
for k, d in dfs.items():
    assert list(d["pair_id"]) == list(base["pair_id"]), k
    base[k] = d["partial_gain_db"].to_numpy()

rng = np.random.default_rng(SEED)
g = base["group_id"].to_numpy()
n = len(base)
idx = rng.integers(0, n, size=(R, n))
uid, inv = np.unique(g, return_inverse=True)
groups = [np.where(inv == u)[0] for u in range(len(uid))]
# group bootstrap: draw groups with replacement, expand to pair indices
gidx = rng.integers(0, len(groups), size=(R, len(groups)))


def boot_mean(x):
    return np.array([x[np.concatenate([groups[j] for j in row])].mean() for row in gidx])


def summarize(x, y=None):
    if y is None:
        obs = float(np.mean(x)); dist = boot_mean(x)
    else:
        obs = float(np.mean(x - y)); dist = boot_mean(x - y)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    p = float(2 * min((dist <= 0).mean(), (dist >= 0).mean()))
    return {"mean": obs, "ci_low": float(lo), "ci_high": float(hi),
            "p_raw": max(p, 2.0 / (R + 1)), "p_holm": min(1.0, max(p, 2.0 / (R + 1)) * 3)}

res = {"seed": SEED, "replicates": R, "n_pairs": n, "n_groups": len(uid),
       "deviation": "25k/55k checkpoints absent; available fp32 snapshots base50k, ft_v2(70k), released(~725k) used",
       "snapshots": {k: summarize(base[k].to_numpy()) for k in files},
       "comparisons": {
           "ft_v2_minus_base50k": summarize(base["ft_v2"].to_numpy(), base["base50k"].to_numpy()),
           "released_minus_base50k": summarize(base["released"].to_numpy(), base["base50k"].to_numpy()),
           "released_minus_ft_v2": summarize(base["released"].to_numpy(), base["ft_v2"].to_numpy()),
       }}
# archived doubling point estimate without per-pair CI
arch = pd.read_csv(D / "archived_curve_table.csv")
res["archived_doubling"] = {"from_k": 25, "to_k": 50,
                            "gain_db": float(arch.loc[arch["iteration"] == 50000, "partial_gain_db"].iloc[0]
                                             - arch.loc[arch["iteration"] == 25000, "partial_gain_db"].iloc[0]),
                            "per_pair_ci": "NOT AVAILABLE"}
c = res["comparisons"]["ft_v2_minus_base50k"]
res["gate_b"] = {
    "bar_db": 0.5,
    "certified_doubling_available": False,
    "archived_point_estimate_exceeds_bar": res["archived_doubling"]["gain_db"] > 0.5,
    "available_comparison_mean": c["mean"],
    "available_comparison_ci": [c["ci_low"], c["ci_high"]],
    "status": "FAIL",
    "reason": "no doubling pair with per-pair CI; archived 25k->50k point estimate cannot be certified; available 50k->70k gain is below the 0.5 dB bar",
}
res["gate_c"] = {"status": "NOT RUN", "reason": "STOP after gate (b) failed"}
res["gate_d"] = {"status": "NOT RUN", "reason": "STOP after gate (b) failed"}
res["verdict"] = "STOP (procedural, not evidence that longer training is worse)"
(OUT / "e3_gate_certification.json").write_text(json.dumps(res, indent=2))
pd.DataFrame([{"snapshot": k, **v} for k, v in res["snapshots"].items()]).to_csv(
    OUT / "e3_snapshot_summary.csv", index=False)
print(json.dumps(res, indent=2))
