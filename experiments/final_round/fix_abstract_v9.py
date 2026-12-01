from pathlib import Path

p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
start = next(i for i, l in enumerate(L) if l.strip() == "abs_text = (")
end = next(i for i in range(start, len(L)) if L[i].strip() == ")")
block = '''    abs_text = (
    "Dermoscopic hair removal is often assumed to improve automated lesion "
    "classification. We compared original images, classical DullRazor removal and a "
    "rebuilt DM-AHR diffusion remover on a lesion-grouped 70/15/15 split of 10,015 "
    "HAM10000 images with a 128 px geometry control. A hair detector retuned on "
    "independent data had held-out specificity "
    + fnum(FINAL["detector_heldout"]["retuned"]["image_specificity"], 3)
    + " and sensitivity "
    + fnum(FINAL["detector_heldout"]["retuned"]["image_sensitivity"], 3)
    + " (old detector specificity "
    + fnum(FINAL["detector_heldout"]["old_frozen"]["image_specificity"], 3)
    + ", sensitivity "
    + fnum(FINAL["detector_heldout"]["old_frozen"]["image_sensitivity"], 3)
    + "). Classification used a two-level lesion-group and seed bootstrap with "
    "Holm correction. Full-test macro-F1 (three seeds) was "
    + _arm_mean(STATS, "A") + " (original), " + _arm_mean(STATS, "B")
    + " (DullRazor), " + _arm_mean(STATS, "Cv2") + " (DM-AHR-rebuilt) and "
    + _arm_mean(STATS, "Astar") + " (128 px control); the eight-seed control was "
    + _arm_mean(STATS8, "Astar") + ". No cleaned arm improved significantly. On "
    "synthetic pairs DullRazor exceeded the rebuilt diffusion arm by 2.63 dB at 128 "
    "px, while the released checkpoint reached 35.24 dB on DERMAHAIR against "
    "25.34 dB for the rebuilt arm, and under the authors' 16 px condition reached "
    + fnum(E12["e1"]["per_setting"]["released_authors16_2000"]["psnr_up"], 2)
    + " dB; the reported 41.04 dB was not reproduced under the tested 16 px "
    "condition, which does not identify the authors' full protocol. "
    "H1 is mixed and benchmark-dependent. H2 is inconclusive and underpowered: only "
    + str(REC["detector"]["test"]["present"]) + "/" + str(REC["detector"]["test"]["n"])
    + " (" + fnum(REC["detector"]["test"]["pct"], 1) + "%) test images were flagged "
    "hair-present by the retuned detector, limiting the hair-present subset; this is "
    "detector-defined prevalence, not established ground truth. "
    "H3 is not testable here because primary Grad-CAM was excluded and the remaining "
    "maps were struck by seed spread. A pre-specified rule returned STOP. "
    "Research prototype only."
    )'''.split("\n")
L[start:end + 1] = block
p.write_text("\n".join(L), encoding="utf-8")
print("abstract rewritten")
