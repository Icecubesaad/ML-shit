"""Final fixes to scripts/94_build_full_paper.py. All experimental numbers come from artifacts."""
import re
from pathlib import Path

p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")


def rep(old, new):
    """Replace a block, matching indentation flexibly but preserving relative indent."""
    global s
    old_lines = old.strip("\n").split("\n")
    pattern = r"[ \t]*\n[ \t]*".join(re.escape(ln.strip()) for ln in old_lines)
    matches = list(re.finditer(pattern, s))
    assert len(matches) == 1, (len(matches), old[:140])
    m = matches[0]
    line_start = s.rfind("\n", 0, m.start()) + 1
    base = re.match(r"[ \t]*", s[line_start:]).group(0)
    new_lines = new.strip("\n").split("\n")
    new_base = len(new_lines[0]) - len(new_lines[0].lstrip())
    out = []
    for ln in new_lines:
        rel = max(0, (len(ln) - len(ln.lstrip())) - new_base)
        out.append(base + " " * rel + ln.lstrip())
    s = s[:m.start()] + "\n".join(out) + s[m.end():]


# 1. Abstract: missing "and"; primary Grad-CAM excluded from H3
rep('        + fnum(DR["psnr_up"], 2) + " dB for retuned DullRazor "\n'
    '        + fnum(REC["dermahair_matched"]["cv2_psnr_matched"], 2)\n'
    '        + " dB for our Cv2 arm. H2 is inconclusive and underpowered: point estimates favour "',
    '        + fnum(DR["psnr_up"], 2) + " dB for retuned DullRazor and "\n'
    '        + fnum(REC["dermahair_matched"]["cv2_psnr_matched"], 2)\n'
    '        + " dB for our Cv2 arm. H2 is inconclusive and underpowered: point estimates favour "')
rep('        "original images but no comparison survives Holm correction. Explanation maps were weak, with "\n'
    '        "primary Grad-CAM near the random-patch baseline (about 0.19-0.20). The published 41.04 dB figure was "',
    '        "original images but no comparison survives Holm correction. Primary Grad-CAM was near the "\n'
    '        "random-patch baseline and is not interpretable for lesion localisation; H3 rests on attention "\n'
    '        "rollout and the patch-grid sensitivity map. The published 41.04 dB figure was "')

# 1 (all occurrences): terminology
s = s.replace("pre-registered", "pre-specified (committed before the run)")

# 2. Discussion VI.C fragment
rep('              "could not be certified; gates (c) and (d) were not run after the STOP. The released "\n'
    '              "iteration-curve evidence. Stopping followed the pre-specified (committed before the run) rule, "',
    '              "could not be certified; gates (c) and (d) were not run after the STOP. The "\n'
    '              "released-checkpoint comparison is contextual only and was not used as "\n'
    '              "iteration-curve evidence for our lineage. Stopping followed the "\n'
    '              "pre-specified (committed before the run) rule, "')

# 5. Figure citations inside methods
rep('               "Figure 1 shows the gate.")',
    '               "Figure 1 shows the gate. Figure 7 shows detector overlays on an "\n'
    '               "independent real-hair set scored with a separate detector configuration.")')
rep('               "lesion pixels changed by more than 10/255 and the mean change was 1.36/255.")',
    '               "lesion pixels changed by more than 10/255 and the mean change was 1.36/255. "\n'
    '               "Figure 6 shows before/after examples on " + str(REC["fig6"]["n"]) +\n'
    '               " hair-flagged validation images sampled with seed " +\n'
    '               str(REC["fig6"]["selection_seed"]) + " from " +\n'
    '               str(REC["fig6"]["pool_hair_present_val"]) +\n'
    '               " hair-present validation images.")')

# 8. Overlap of synthetic-pair photographs with hair-present test images
rep('     " window, and LPIPS used the AlexNet backend (lpips 0.1.4). ")',
    '     " window, and LPIPS used the AlexNet backend (lpips 0.1.4). ")\n'
    '     para(doc, "Of the " + str(REC["synthetic_hair_overlap"]["synthetic_photos"]) +\n'
    '              " test photographs used for the 400 synthetic pairs, " +\n'
    '              str(REC["synthetic_hair_overlap"]["overlap"]) + " were also among the " +\n'
    '              str(REC["synthetic_hair_overlap"]["hair_present_test"]) +\n'
    '              "-image hair-present test subset (" +\n'
    '              fnum(REC["synthetic_hair_overlap"]["pct_of_synthetic_photos"], 2) +\n'
    '              "% of synthetic photographs and " +\n'
    '              fnum(REC["synthetic_hair_overlap"]["pct_of_hair_present_test"], 2) +\n'
    '              "% of the hair-present subset). The two evaluations therefore overlap only "\n'
    '              "partially and are kept as separate endpoints.")')

# 9. Separate dermatologist-level claim [6] from ISIC challenge references [7], [8]; cite [21]
rep('    para(doc, "Dermoscopy improves diagnostic accuracy over naked-eye examination [4], [5]. Deep "\n'
    '              "convolutional networks subsequently matched dermatologist performance on ISIC "\n'
    '              "challenge data and in curated benchmarks [6]-[8]. EfficientNet ensembles with metadata remained competitive [22], "',
    '    para(doc, "Dermoscopy improves diagnostic accuracy over naked-eye examination [4], [5]. Deep "\n'
    '              "convolutional networks reached dermatologist-level performance in a curated "\n'
    '              "study [6], while the ISIC challenges supplied benchmark datasets and "\n'
    '              "evaluation settings [7], [8]; the collection is accessible through the ISIC "\n'
    '              "Archive [21]. EfficientNet ensembles with metadata remained competitive [22], "')

# 4. Table IX caption: geometry-matched v2 random-patch baseline
rep('     table(doc, ["Arm", "Grad-CAM ln1", "Grad-CAM patch", "Rollout", "Gaussian", "Random"], xrows,\n'
    '           caption="Lesion recall in the classifier frame. Gaussian is a fixed-centre control; Random "\n'
    '                   "is the random-patch baseline from the earlier eight-seed analysis (superseded "\n'
    '                   "for arm scores, retained here as a baseline reference). Sources: phase6_xai_summary_v2.csv; "\n'
    '                   "xai_v2_analysis/xai_arm_summary_test.csv.")',
    '     table(doc, ["Arm", "Grad-CAM ln1", "Grad-CAM patch", "Rollout", "Gaussian", "Random"], xrows,\n'
    '           caption="Lesion recall in the classifier frame. Gaussian is a fixed-centre control. "\n'
    '                   "Random is the shuffled-mask random-patch baseline computed per image in "\n'
    '                   + REC["random_patch_v2"]["frame"] + " (" +\n'
    '                   fnum(REC["random_patch_v2"]["A"], 3) + " for A/B and " +\n'
    '                   fnum(REC["random_patch_v2"]["Astar"], 3) + " for A*/Cv2), so it is "\n'
    '                   "geometry-matched to the v2 arm scores. Sources: phase6_xai_summary_v2.csv; "\n'
    '                   "xai_v2_analysis/xai_arm_summary_test.csv and its per-image files.")')

# 3/4. XAI wording and per-image border diagnosis
rep('     para(doc, "The random-patch baseline (about 0.19-0.20) is a shuffled-mask reference; "\n'
    '     "the fixed-centre Gaussian control is a centre-biased geometric map. "\n'
    '     "Neither is a learned chance level. Primary Grad-CAM recall is near the "\n'
    '     "random-patch baseline for most arms (Cv2 is slightly above it), and all "\n'
    '     "between-arm recall comparisons were struck by the seed-spread rule, so "\n'
    '     "H3 is inconclusive.")',
    '     para(doc, "The random-patch baseline (about 0.19-0.20) is a shuffled-mask reference and "\n'
    '     "the fixed-centre Gaussian control is a centre-biased geometric map; neither is a "\n'
    '     "learned chance level. Primary Grad-CAM recall is near the geometry-matched "\n'
    '     "random-patch baseline for most arms (Cv2 is slightly above it). The border "\n'
    '     "diagnosis below did not establish a cause for its hot spots, so primary Grad-CAM "\n'
    '     "is treated as uninterpretable for lesion localisation and excluded from the H3 "\n'
    '     "argument. H3 therefore rests on attention rollout and the patch-grid sensitivity "\n'
    '     "map, both still subject to the seed-spread rule; H3 is inconclusive.")')

_i0 = s.index('    if BORDER is not None:')
_i1 = s.index('    if GS is not None:', _i0)
old_border = s[_i0:_i1]
new_border = (
    '     if "gradcam_cause" in REC:\n'
    '         bc = REC["gradcam_cause"]\n'
    '         para(doc, "A pre-specified per-image diagnosis on " + str(bc["n"]) +\n'
    '                   " validation images (arm A, seed 42) found " +\n'
    '                   str(bc["edge_dominated_ln1"]) + "/" + str(bc["n"]) +\n'
    '                   " edge-dominated primary maps (more than half of the top-20% saliency "\n'
    '                   "in the outer " + str(bc["edge_ring_px"]) + " px), " +\n'
    '                   str(bc["token_norm_outliers"]) + "/" + str(bc["n"]) +\n'
    '                   " token-norm outliers and " + str(bc["artefact_supported"]) + "/" +\n'
    '                   str(bc["n"]) + " images satisfying the artefact-token criterion. The "\n'
    '                   "alternative patch-grid layer had a lower edge/centre ratio in " +\n'
    '                   str(bc["alt_less_edge"]) + "/" + str(bc["n"]) +\n'
    '                   " images. Zeroing outer tokens reduced mean edge share from " +\n'
    '                   fnum(bc["mean_edge_share_ln1"], 3) + " to " +\n'
    '                   fnum(bc["mean_edge_share_after_zero"], 3) +\n'
    '                   " while mean lesion recall changed by " +\n'
    '                   fnum(bc["mean_recall_delta"], 3) + ". The pre-specified cause criterion "\n'
    '                   "was " + ("met" if bc["cause_criterion_met"] else "not met") +\n'
    '                   "; " + ("border tokens explain the localisation artefact" if\n'
    '                            bc["cause_criterion_met"] else\n'
    '                            "no cause for the border activation was established") +\n'
    '                   ". Primary Grad-CAM is therefore excluded from the H3 argument. "\n'
    '                   "Source: reports/gradcam_border_prespec.md and "\n'
    '                   "final_round/gradcam_cause_per_image.csv.")\n'
    '     elif BORDER is not None:\n'
    '         para(doc, "Border and corner hot spots were investigated on 12 validation images. "\n'
    '                   "Edge tokens had slightly higher mean norm than centre tokens (" +\n'
    '                   fnum(BORDER["token_norm_edge_mean"]["mean"], 3) + " vs " +\n'
    '                   fnum(BORDER["token_norm_center_mean"]["mean"], 3) +\n'
    '                   "); zeroing the outer 24 px changed confidence by " +\n'
    '                   fnum(BORDER["edge_ablation_confidence_drop"]["mean"], 3) +\n'
    '                   " on average. These aggregate data do not identify a cause.")\n'
)
new_border = "\n".join(ln[1:] if ln.startswith(" ") else ln for ln in new_border.split("\n"))
s = s.replace(old_border, new_border, 1)

# 6. Remove duplicate cost row and state the priced total is a lower bound
rep('     ["Verification and final round", "$0.10 + $1.39 estimated", "A100 wall clock; 5 USD soft cap"],\n'
    '     ["Verification and final round", "$0.10 + $1.39 estimated", "A100 wall clock; 5 USD soft cap"],\n',
    '     ["Verification and final round", "$0.10 + $1.39 estimated", "A100 wall clock; 5 USD soft cap"],\n')
rep('     "were read from the provider page on 11 November 2026. Entries whose "\n'
    '     "GPU type is only \'cuda\' are not priced; no invoice-level cost is "\n'
    '     "claimed.")',
    '     "were read from the provider page on 11 November 2026. Priced rows sum to $" +\n'
    '     fnum(REC["gpu_cost_usd_estimated"]["priced_total"], 2) + "; entries whose GPU "\n'
    '     "type is only \'cuda\' or A10 (" +\n'
    '     fnum(REC["gpu_hours"]["unspecified_cuda"] + REC["gpu_hours"]["A10"], 2) +\n'
    '     " GPU-h) are not priced, so this is a lower bound, not an invoice amount.")')

# 7. Table XIX Holm p from bootstrap floor
rep('        fnum(q["bootstrap_p_holm"], 3)])',
    '        q["holm_display"]])')

# 5. Figure 6 rebuilt from hair-flagged validation images
rep('     figure(doc, CE / "point2_dullrazor_20_before_after.png",\n'
    '            "Retuned-DullRazor on 20 distinct validation images (top: before; bottom: "\n'
    '            "after). "\n'
    '            "Frozen parameters: detector kernel 11, black-hat and top-hat thresholds 24, "\n'
    '            "min component area 40, dilation 3x3 twice; Telea inpainting radius 3, mask "\n'
    '            "dilation 3x3 once. Source: archived verification sheet.", width=6.6)',
    '     figure(doc, FR / "fig6_dullrazor_hairflagged_20.png",\n'
    '            "Frozen retuned DullRazor on " + str(REC["fig6"]["n"]) +\n'
    '            " distinct hair-flagged validation images (top: before; bottom: after), "\n'
    '            "sampled with seed " + str(REC["fig6"]["selection_seed"]) + " from " +\n'
    '            str(REC["fig6"]["pool_hair_present_val"]) +\n'
    '            " hair-present validation images. Detector kernel 11, black-hat and top-hat "\n'
    '            "thresholds 24, min component area 40, dilation 3x3 twice; Telea inpainting "\n'
    '            "radius 3, mask dilation 3x3 once. Source: final_round/fig6_selection.csv.", width=6.6)')

p.write_text(s, encoding="utf-8")
print("patched", len(s))
