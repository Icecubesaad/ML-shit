"""Redraw Fig. 5 from certified fp32 snapshot data: points with CIs, one precision."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
d = json.loads((ROOT / "reports/final_round/e3_gate_certification.json").read_text())
items = [(50, "base50k"), (70, "ft_v2"), (725, "released")]
x = [i[0] for i in items]
y = [d["snapshots"][k]["mean"] for _, k in items]
lo = [d["snapshots"][k]["ci_low"] for _, k in items]
hi = [d["snapshots"][k]["ci_high"] for _, k in items]
fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(x, y, yerr=[a - b for a, b in zip(y, lo)], fmt="o", capsize=4,
            color="#1f77b4", label="fp32 re-scored snapshots")
ax.set_xscale("log")
ax.set_xticks(x); ax.set_xticklabels(["50k", "70k", "~725k"])
ax.set_xlabel("Generator iterations")
ax.set_ylabel("Partial-noise PSNR gain over hairy input (dB)")
ax.set_title("Validation-only snapshot gains (fp32; 95% CIs)")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
p = ROOT / "artifacts/figures/iteration_curve_final.png"
p.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(p, dpi=300)
plt.close(fig)
print(p)
