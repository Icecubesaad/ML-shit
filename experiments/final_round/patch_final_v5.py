"""Exact line-block fixes for the final paper generator.

Match keys are unique substrings of existing lines; replacements use @ = that
line's indentation, @@ = +4 spaces. No flexible regex matching.
"""
from pathlib import Path

p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")


def rep_mark(first, new, last=None):
    global s
    lines = s.split("\n")
    hits = [i for i, ln in enumerate(lines) if first in ln]
    assert len(hits) == 1, (len(hits), first[:100])
    i0 = hits[0]
    i1 = i0 if last is None else next(
        (i for i in range(i0, len(lines)) if last in lines[i]), None)
    assert i1 is not None, last
    base = lines[i0][:len(lines[i0]) - len(lines[i0].lstrip())]
    repl = []
    for ln in new.strip("\n").split("\n"):
        k = len(ln) - len(ln.lstrip("@"))
        repl.append(base + "    " * (k - 1) + ln[k:].lstrip() if k else ln)
    lines[i0:i1 + 1] = repl
    s = "\n".join(lines)


# 1. Define the term once in III.G, then use the short form everywhere else.
rep_mark('para(doc, "The iteration decision was pre-specified (committed before the run) in a file committed before any run',
         '@para(doc, "In this paper, pre-specified means committed to a file before the relevant run. "\n'
         '@          "The iteration decision was pre-specified in a file committed before any run, with a "\n'
         '@          "USD 10 cap and four GO gates. Scripts were committed before execution. Failed jobs "\n'
         '@          "were fixed and rerun rather than bypassed. Every skip, hash and cost entry was logged.")',
         'Every skip, hash and cost entry was logged.")')
s = s.replace("pre-specified (committed before the run)", "pre-specified")

# 2. Abstract: H3 not testable, descriptive off-centre rollout, consistent verdict
rep_mark('"original images but no comparison survives Holm correction. Primary Grad-CAM was near the "',
         '@                 "original images but no comparison survives Holm correction. H3 is not testable here: "\n'
         '@         "primary Grad-CAM (ln_1) is excluded and rollout/patch-grid comparisons were struck by "\n'
         '@         "the seed-spread rule. Off-centre rollout recall exceeded the shifted-Gaussian control by "\n'
         '@         + fnum(min(q["delta"] for q in REC["rollout_offcentre_vs_shiftgauss"].values()), 3) + "-"\n'
         '@         + fnum(max(q["delta"] for q in REC["rollout_offcentre_vs_shiftgauss"].values()), 3) +\n'
         '@         " recall points across arms (Fig. 4, descriptive only). The published 41.04 dB figure was "',
         '"rollout and the patch-grid sensitivity map. The published 41.04 dB figure was "')
rep_mark('"H1 is benchmark-dependent, H2 is inconclusive and underpowered, and H3 is inconclusive."',
         '@         "H1 is benchmark-dependent, H2 is inconclusive and underpowered, and H3 is not testable here."')

# 3. Methods III: pilot label and unresolved-recall flag
rep_mark('"controls, neither a learned chance level.")',
         '@     "controls, neither a learned chance level.")\n'
         '@     para(doc, "A pre-specified pilot on " + str(REC["gradcam_cause"]["n"]) +\n'
         '@              " validation images (arm A, seed 42) examined border saliency; it is a pilot, "\n'
         '@              "not a confirmatory test. Removing edge saliency changed lesion recall by only " +\n'
         '@              fnum(REC["gradcam_cause"]["mean_recall_delta"], 3) +\n'
         '@              " on average, so the cause of the border activation remains unresolved.")',
         '"controls, neither a learned chance level.")')

# 4. Results V.D: pilot label and explicit unresolved observation
rep_mark('"A pre-specified per-image diagnosis on " + str(bc["n"]) +',
         '@         para(doc, "A pre-specified per-image pilot on " + str(bc["n"]) +')
rep_mark('". Primary Grad-CAM is therefore excluded from the H3 argument. "',
         '@                   ". Removing edge saliency therefore barely changed lesion recall, and the "\n'
         '@                   "cause remains unresolved. Primary Grad-CAM is therefore excluded from the "\n'
         '@                   "H3 argument. Source: reports/gradcam_border_prespec.md and "',
         '"final_round/gradcam_cause_per_image.csv.")')

# 5. Consistent H3 verdict in results, discussion and conclusion
rep_mark('"map, both still subject to the seed-spread rule; H3 is inconclusive.")',
         '@     "map, both still subject to the seed-spread rule; H3 is not testable here.")')
rep_mark('"magnitude; this is not proof of no effect. H3 is inconclusive because "',
         '@    "magnitude; this is not proof of no effect. H3 is not testable here: primary "\n'
         '@    "Grad-CAM (ln_1) was excluded as uninterpretable and rollout/patch-grid "\n'
         '@    "comparisons were struck by the seed-spread rule. Off-centre rollout recall "\n'
         '@    "exceeded the shifted-Gaussian control by " +\n'
         '@    fnum(min(q["delta"] for q in REC["rollout_offcentre_vs_shiftgauss"].values()), 3) + "-" +\n'
         '@    fnum(max(q["delta"] for q in REC["rollout_offcentre_vs_shiftgauss"].values()), 3) +\n'
         '@    " recall points across arms, a descriptive observation from Fig. 4.")',
         '"were struck by the seed-spread rule.")')
rep_mark('"and underpowered, and H3 remains inconclusive. The released checkpoint "',
         '@    "and underpowered, and H3 is not testable here. The released checkpoint "')

# 6. Fig. 5 caption with precision per point and three lineage snapshots
rep_mark('figure(doc, FIGS / "iteration_curve.png",',
         '@    figure(doc, FIGS / "iteration_curve.png",\n'
         '@           "Validation-only partial-noise gain versus generator iterations. Circles: three "\n'
         '@           "snapshots on our lineage (25k, 50k, 55k; archived bf16). Square, triangle and cross: "\n'
         '@           "the 50k snapshot, the 70k fine-tune and the released checkpoint re-scored in fp32. "\n'
         '@           "Source: reports/iteration_decision.md.")',
         '"Validation-only partial-noise gain versus generator iterations. Source: reports/iteration_decision.md.")')

# 7. Appendix A pointer to Table XVII
rep_mark('"the model frame), so overlap values are area-dependent; the mask-area-normalised "',
         '@               "the model frame), so overlap values are area-dependent. Table XVII reports the "\n'
         '@               "mask-area-normalised lesion-masking confidence drop on " + str(MN["A"]["n"]) +\n'
         '@               " test images with " + str(len(MN["A"]["seeds"].split(";"))) +\n'
         '@               " seeds.", size=9)',
         '"lesion-masking result is reported in Appendix F.", size=9)')

# 8. Delete Table XVI; keep artifact-derived sentence and D36 paragraph
rep_mark('table(doc, ["Item", "Setting / result"], [',
         '@        para(doc, "A separate mask-restricted fill was frozen on " + str(int(p2["n"])) +\n'
         '@                  " validation images (tau=" + str(int(p2["tau"])) + ", dilate=" +\n'
         '@                  str(int(p2["dilate"])) + "). It preserved " +\n'
         '@                  f"{float(p2[\'unchanged_fraction\'])*100:.2f}% of original pixels, the complement "\n'
         '@                  "of the masked region, not an independent image-quality measure. No "\n'
         '@                  "PSNR or SSIM was computed for this fill.", size=9)',
         '"the 0.38% masked region, not an independent image-quality metric.")')

# 9. Qualify reference [3] as US data
rep_mark('para(doc, "Skin cancers, including melanoma and keratinocyte carcinoma, are common "',
         '@     para(doc, "Skin cancers, including melanoma and keratinocyte carcinoma, are common "\n'
         '@     "malignancies globally [1], [2]; reference [3] reports United States figures, while "\n'
         '@     "benign pigmented lesions are frequent in dermoscopic "',
         '"malignancies [1]-[3], while benign pigmented lesions are frequent in dermoscopic "')

p.write_text(s, encoding="utf-8")
print("patched", len(s), "long-form count", s.count("pre-specified (committed before the run)"))
