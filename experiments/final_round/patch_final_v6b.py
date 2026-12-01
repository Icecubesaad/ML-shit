"""Second part of the final manuscript patch (uses E1/E2/E4 artifacts)."""
from pathlib import Path

p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")
LINES = s.split("\n")


def rep_mark(first, new, last=None):
    global s, LINES
    hits = [i for i, ln in enumerate(LINES) if first in ln]
    assert len(hits) == 1, (len(hits), first[:110])
    i0 = hits[0]
    i1 = i0 if last is None else next((i for i in range(i0, len(LINES)) if last in LINES[i]), None)
    assert i1 is not None, last
    base = LINES[i0][:len(LINES[i0]) - len(LINES[i0].lstrip())]
    out = []
    for ln in new.strip("\n").split("\n"):
        k = len(ln) - len(ln.lstrip("@"))
        out.append(base + "    " * (k - 1) + ln[k:].lstrip() if k else ln)

    LINES[i0:i1 + 1] = out
    s = "\n".join(LINES)


# 1. Detector section: correct sensitivity direction, objective, and what actually changed
rep_mark('"The retuned detector\'s image sensitivity is 0.570, so it misses about 43% "',
         '@              "The retuned detector\'s held-out sensitivity fell to " +\n'
         '@              fnum(FINAL["detector_heldout"]["retuned"]["image_sensitivity"], 3) +\n'
         '@              " (" + fnum(d["sens_ci"][0], 3) + "-" + fnum(d["sens_ci"][1], 3) +\n'
         '@              "), while specificity rose from " +\n'
         '@              fnum(FINAL["detector_heldout"]["old_frozen"]["image_specificity"], 3) +\n'
         '@              " (old sensitivity " +\n'
         '@              fnum(FINAL["detector_heldout"]["old_frozen"]["image_sensitivity"], 3) +\n'
         '@              ") to " + fnum(d["spec_ci"][0], 3) + "-" + fnum(d["spec_ci"][1], 3) +\n'
         '@              ". The grid search evaluated " + str(FINAL["detector_grid"]["n_grid"]) +\n'
         '@              " tuning configurations and maximised pixel Dice subject to image-level "\n'
         '@              "balanced accuracy at least 0.6; it therefore did not improve sensitivity "\n'
         '@              "and misses about 43% of labelled hair-positive images. After retuning, "\n'
         '@              "clean generator targets were re-selected from images flagged hair-absent "\n'
         '@              "and hairy sources from images flagged hair-present; generator weights, "\n'
         '@              "the frozen split and original images were unchanged. Hair-present "\n'
         '@              "classifier subsets and classical-removal masks were regenerated under the "\n'
         '@              "retuned flag. Recomputed from the frozen manifest, hair-present counts are "\n'
         '@              "train " + str(dcnt["train"]["present"]) + "/" + str(dcnt["train"]["n"]) +\n'
         '@              " (" + fnum(dcnt["train"]["pct"], 2) + "%), validation " +\n'
         '@              str(dcnt["val"]["present"]) + "/" + str(dcnt["val"]["n"]) + " (" +\n'
         '@              fnum(dcnt["val"]["pct"], 2) + "%), test " +\n'
         '@              str(dcnt["test"]["present"]) + "/" + str(dcnt["test"]["n"]) + " (" +\n'
         '@              fnum(dcnt["test"]["pct"], 2) + "%); overall " +\n'
         '@              str(dcnt["all"]["present"]) + "/" + str(dcnt["all"]["n"]) + " (" +\n'
         '@              fnum(dcnt["all"]["pct"], 2) + "%). About 43% of labelled hair-positive "\n'
         '@              "images pass through unflagged, contaminating the clean-reference pool. "\n'
         '@              "Figure 1 shows the gate. Figure 7 shows dataset annotations beside "\n'
         '@              "retuned-detector output on four independent images.")',
         'independent real-hair set scored with a separate detector configuration.')

# 2. Replace the uncited novelty claim
rep_mark('"Prior evaluations rarely combine a frozen lesion-grouped split, matched "',
         '@    para(doc, "The present design combines a frozen lesion-grouped split, matched "\n'
         '@              "input arms, a leakage-controlled protocol, pre-specified statistics and "\n'
         '@              "an audit of the published checkpoint [14]. Its contributions are:")',
         'Its contributions are:")')

# 3. Fig. 5 redrawn from certified fp32 snapshots
rep_mark('figure(doc, FIGS / "iteration_curve.png",',
         '@    figure(doc, FIGS / "iteration_curve_final.png",\n'
         '@           "Validation-only partial-noise gain at three available snapshots, all "\n'
         '@           "re-scored in fp32 with 95% bootstrap intervals. No trend line to the "\n'
         '@           "released checkpoint is implied.")',
         'Source: reports/iteration_decision.md.")')

# 4. Fig. 7 corrected: annotations vs detector output
rep_mark('figure(doc, ROOT / "reports/real_hair_validation/mendeley_contact_sheet.png",',
         '@    figure(doc, FR / "fig7_detector_vs_annotation.png",\n'
         '@           "Four independent real-hair images. Columns: original, dataset hair "\n'
         '@           "annotation, retuned-detector mask, detector overlay. The thin strokes "\n'
         '@           "are annotations, not detector output.", width=6.6)',
         'Source: external validation sheet.", width=6.6)')

# 5. Power statement after classification discussion
rep_mark('"), which does not survive correction. Figure 3 shows the arm means.")',
         '@              "which does not survive correction. Only " +\n'
         '@              str(FINAL["power_note"]["hair_present_test_images"]) + " of " +\n'
         '@              str(FINAL["power_note"]["full_test_images"]) + " test images (" +\n'
         '@              fnum(FINAL["power_note"]["fraction_different"] * 100, 1) +\n'
         '@              "%) are detector-flagged as hair-present; the paired image-quality "\n'
         '@              "analysis reports a minimum detectable difference of " +\n'
         '@              fnum(FINAL["image_quality_bootstrap"]["mdd_80pct_by_contrast"]["Cv2-B_render_128px"], 2) +\n'
         '@              " dB at 80% power. The hair-present subset is too small for smaller "\n'
         '@              "differences. Figure 3 shows the arm means.")',
         'which does not survive correction. Figure 3 shows the arm means.")')

p.write_text("\n".join(LINES), encoding="utf-8")
print("part 2 patched")
