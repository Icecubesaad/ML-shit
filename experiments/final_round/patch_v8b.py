from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")
s = s.replace("Pre-specified for v2 reanalysis", "Pre-spec. v2 reanalysis")
old = '''    table(doc, ["Subset", "Comparison", "Family", "Difference", "95% CI", "p raw", "Holm p"], lines,
    caption="Three-seed comparisons with family and unadjusted p. No Holm-adjusted p is below 0.05.")
'''
new = '''    para(doc, "The full three-seed comparison table, with family labels, raw p and "
              "Holm-adjusted p, is in supplement S13. Pre-spec. v2 reanalysis means "
              "pre-specified for the post-v1 reanalysis of the same frozen test cohort; "
              "it is not an independent replication. No Holm-adjusted p is below 0.05.")
'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
old2 = '''    table(doc, ["Method", "Held-out n", "PSNR (dB)", "95% CI", "SSIM", "Protocol"], e2rows,
          caption="Exploratory DERMAHAIR hash-split evaluation. Tuning n=" +
'''
new2 = '''    table(doc, ["Method", "Held-out n", "PSNR (dB)", "95% CI", "SSIM", "Protocol"], e2rows,
          widths=[1.15, 0.55, 0.6, 0.85, 0.5, 1.8],
          caption="Exploratory DERMAHAIR hash-split evaluation. Tuning n=" +
'''
assert s.count(old2) == 1, s.count(old2)
s = s.replace(old2, new2)
p.write_text(s, encoding="utf-8")
print("patched v8b")
