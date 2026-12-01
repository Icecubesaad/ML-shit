"""Audit the rebuilt PDF's key numbers against the source artifacts."""
import json
import re
from pathlib import Path

import pandas as pd
import fitz

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "reports/real_hair_validation/v2"
FR = ROOT / "reports/final_round"
LOGS = ROOT / "artifacts/logs"
pdf = fitz.open(ROOT / "artifacts/reports/Full_Research_Paper.pdf")
text = re.sub(r"\s+", " ", " ".join(p.get_text() for p in pdf))


def has(value):
    assert str(value) in text, f"missing from PDF: {value}"


stats = pd.read_csv(V2 / "phase6_statistical_comparisons_v2.csv")
stats8 = pd.read_csv(V2 / "phase6_statistical_comparisons_v2_8seed.csv")
qual = pd.read_csv(V2 / "phase6_h1_quality_v2.csv")
rec = json.loads((LOGS / "final_reconciliation.json").read_text())
final = json.loads((LOGS / "final_stats.json").read_text())
e3 = json.loads((FR / "e3_gate_certification.json").read_text())
e12 = json.loads((FR / "e1_e2_summary.json").read_text())

# Cohort and split
audit = json.loads((LOGS / "data_audit.json").read_text())
has(f"{audit['collection_total']:,}")
has(f"{audit['c0_decoded']:,}")
has(f"{audit['c0_extra']:,}")

# Four arms, three and eight seeds, read from the comparison artifacts
for df in (stats, stats8):
    for comp, sides in (("A-B", ("a", "b")), ("A-Cv2", ("a", "b")), ("A-Astar", ("a", "b"))):
        row = df[(df["subset"] == "full") & (df["comparison"] == comp)].iloc[0]
        for side in sides:
            has(f"{row[f'arm_{side}_mean']:.3f}")

# Detector prevalence and synthetic-photo overlap
has(f"{rec['detector']['test']['present']}/{rec['detector']['test']['n']}")
has(f"{rec['detector']['test']['pct']:.1f}%")
has(str(rec["synthetic_hair_overlap"]["overlap"]))
has(f"{rec['synthetic_hair_overlap']['pct_of_synthetic_photos']:.2f}%")

# Image quality: released authors' condition and held-out E2
has(f"{e12['e1']['per_setting']['released_authors16_2000']['psnr_up']:.2f} dB")
for key in ("dmahr_released", "dmahr_rebuilt_tuned", "dullrazor_tuned"):
    q = e12["e2"]["held_out_summary"][key]
    has(f"{q['psnr']:.2f}")
    has(f"{q['ssim']:.3f}")

# Iteration decision
for key in ("base50k", "ft_v2", "released"):
    has(f"{e3['snapshots'][key]['mean']:.3f} dB")
gain = e3["comparisons"]["ft_v2_minus_base50k"]
has(f"{gain['mean']:.3f} dB")
has(f"{gain['ci_low']:.3f} to {gain['ci_high']:.3f}")

# Classification power
has(f"{final['power_note']['hair_present_test_images']} of {final['power_note']['full_test_images']}")
has(f"{final['power_note']['fraction_different'] * 100:.1f}%")
for comp in ("A-Cv2",):
    r8 = stats8[(stats8["subset"] == "full") & (stats8["comparison"] == comp)].iloc[0]
    has(f"{r8['mdd_80pct']:.3f} macro-F1")

# Renderer curve count comes from the actual source: rng.integers(8, 20).
src = (ROOT / "src/dm_ahr_vit/data/synthetic_hair.py").read_text()
assert "rng.integers(8, 20)" in src
assert text.count("8-19") == 2 and "8-20" not in text

# References 24 and 25 are cited in bibliography order.
assert "segmentation release [24]" in text
assert "accuracy [25]" in text

# No duplication of the abstract's reproduction statement.
abstract = re.search(r"Abstract\s+(.*?)\s+Index Terms", text, re.I).group(1)
assert abstract.count("41.04") == 1
assert "(7.3%)" in abstract
assert "128 px control" in abstract

print(f"PDF numeric audit PASS: {pdf.page_count} pages, {len(text)} chars checked")
