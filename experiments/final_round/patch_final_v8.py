from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")

def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:140])
    s = s.replace(old, new, count)

s = s.replace("Pre-specified for v2 reanalysis", "Pre-spec. v2 reanalysis")

# Shorter, defined family labels in the eight-seed control table
rep('"Exploratory" if "Cv2" in q["comparison"] else "Pre-spec. v2 reanalysis",',
    '"Exploratory" if "rebuilt" in q["comparison"] else "Pre-spec. v2 reanalysis",')

# E2 table widths
rep('    table(doc, ["Method", "Held-out n", "PSNR (dB)", "95% CI", "SSIM", "Protocol"], e2rows,\n'
    '          caption="Exploratory DERMAHAIR hash-split evaluation. Tuning n=" +',
    '    table(doc, ["Method", "Held-out n", "PSNR (dB)", "95% CI", "SSIM", "Protocol"], e2rows,\n'
    '          widths=[1.15, 0.55, 0.6, 0.85, 0.5, 1.8],\n'
    '          caption="Exploratory DERMAHAIR hash-split evaluation. Tuning n=" +')

# Move the dense three-seed comparison table to the supplement
rep('    table(doc, ["Subset", "Comparison", "Family", "Difference", "95% CI", "p raw", "Holm p"], lines,\n'
    '          caption="Three-seed comparisons with family and unadjusted p. No Holm-adjusted p is below 0.05.")',
    '    para(doc, "The full three-seed comparison table, with family labels, raw p and "\n'
    '              "Holm-adjusted p, is in supplement S13. Pre-spec. v2 reanalysis means "\n'
    '              "pre-specified for the post-v1 reanalysis of the same frozen test cohort; "\n'
    '              "it is not an independent replication. No Holm-adjusted p is below 0.05.")')

p.write_text(s, encoding="utf-8")
print("patched", len(s))
