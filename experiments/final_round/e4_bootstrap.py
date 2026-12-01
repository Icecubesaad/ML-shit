"""E4: two-level lesion-group + seed bootstrap and paired differences from per-image predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "reports/final_round"
C = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
R = 10000
rng = np.random.default_rng(20261201)
p = pd.read_csv(FR / "e4_predictions.csv")
p["y"] = p["label"].map({c: i for i, c in enumerate(C)})
p["q"] = p["pred"].map({c: i for i, c in enumerate(C)})
assert p["y"].notna().all() and p["q"].notna().all()


def macro_f1(cm):
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    f = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, float),
                  where=(2 * tp + fp + fn) > 0)
    return float(f.mean())


rows = []
for (renderer, kind), g in p.groupby(["renderer", "input"]):
    seeds = sorted(g["seed"].unique())
    groups = sorted(g["group_id"].unique())
    matrices = np.zeros((len(seeds), len(groups), 7, 7), dtype=np.int64)
    si = {s: i for i, s in enumerate(seeds)}; gi = {x: i for i, x in enumerate(groups)}
    for r in g.itertuples(index=False):
        matrices[si[r.seed], gi[r.group_id], int(r.y), int(r.q)] += 1
    obs = macro_f1(matrices.sum((0, 1)))
    draws = np.empty(R)
    for b in range(R):
        gs = rng.integers(0, len(groups), len(groups))
        ss = rng.integers(0, len(seeds), len(seeds))
        draws[b] = macro_f1(matrices[ss][:, gs].sum((0, 1)))
    rows.append({"renderer": renderer, "input": kind, "macro_f1": obs,
                 "ci_low": float(np.percentile(draws, 2.5)),
                 "ci_high": float(np.percentile(draws, 97.5)),
                 "n_seeds": len(seeds), "n_groups": len(groups)})
boot = pd.DataFrame(rows)
boot.to_csv(FR / "e4_bootstrap.csv", index=False)
# paired per-seed differences versus hairy, with seed-level spread
wide = boot.pivot(index="renderer", columns="input", values="macro_f1")
diffs = []
for renderer in boot["renderer"].unique():
    for kind in ("dullrazor", "dmahr_rebuilt"):
        a = wide.loc[renderer, kind] - wide.loc[renderer, "hairy"]
        per = p[(p.renderer == renderer) & (p.input == kind)].groupby("seed").apply(
            lambda d: macro_f1(np.array([[((d.y == i) & (d.q == j)).sum()
                                          for j in range(7)] for i in range(7)])))
        base = p[(p.renderer == renderer) & (p.input == "hairy")].groupby("seed").apply(
            lambda d: macro_f1(np.array([[((d.y == i) & (d.q == j)).sum()
                                          for j in range(7)] for i in range(7)])))
        ds = (per - base).to_numpy()
        diffs.append({"renderer": renderer, "input": kind, "difference": float(a),
                      "seed_min": float(ds.min()), "seed_max": float(ds.max()),
                      "n_seeds_positive": int((ds > 0).sum())})
pd.DataFrame(diffs).to_csv(FR / "e4_paired_differences.csv", index=False)
out = {"bootstrap": boot.to_dict("records"), "paired": diffs}
(FR / "e4_bootstrap_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
