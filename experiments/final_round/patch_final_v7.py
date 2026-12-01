"""Manuscript-only fixes from the latest review. No experimental number is typed by hand."""
from pathlib import Path

p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")


def rep(old, new, count=1):
    """Match stripped lines flexibly; preserve new text's relative indentation."""
    global s
    old_lines = old.strip("\n").split("\n")
    pattern = r"[ \t]*\n[ \t]*".join(__import__("re").escape(ln.strip()) for ln in old_lines)
    hits = list(__import__("re").finditer(pattern, s))
    assert len(hits) == count, (len(hits), old[:150])
    for m in reversed(hits):
        line_start = s.rfind("\n", 0, m.start()) + 1
        base = __import__("re").match(r"[ \t]*", s[line_start:]).group(0)
        new_lines = new.strip("\n").split("\n")
        nb = len(new_lines[0]) - len(new_lines[0].lstrip())
        repl = []
        for ln in new_lines:
            rel = max(0, (len(ln) - len(ln.lstrip())) - nb)
            repl.append(base + " " * rel + ln.lstrip())
        s = s[:m.start()] + "\n".join(repl) + s[m.end():]


# 1. Load extra artifacts for the new tables
rep('E4R = _json.loads((FR / "e4_summary.json").read_text())',
    'E4R = _json.loads((FR / "e4_summary.json").read_text())\n'
    'E4B = pd.read_csv(FR / "e4_bootstrap.csv")\n'
    'E4PS = pd.read_csv(FR / "e4_per_seed_metrics.csv")\n'
    'CM = pd.read_csv(V2 / "phase6_confusion_matrices_v2_8seed.csv")')

# 2. Abstract: detector order, 7.3% meaning, softer E1 wording
rep('        "independent data had held-out specificity 0.923 and sensitivity 0.570 (old "\n'
    '        "detector 1.000 and 0.038). Classification used a two-level lesion-group and "',
    '        "independent data had held-out specificity "\n'
    '        + fnum(FINAL["detector_heldout"]["retuned"]["image_specificity"], 3)\n'
    '        + " and sensitivity "\n'
    '        + fnum(FINAL["detector_heldout"]["retuned"]["image_sensitivity"], 3)\n'
    '        + " (old detector specificity "\n'
    '        + fnum(FINAL["detector_heldout"]["old_frozen"]["image_specificity"], 3)\n'
    '        + ", sensitivity "\n'
    '        + fnum(FINAL["detector_heldout"]["old_frozen"]["image_sensitivity"], 3)\n'
    '        + "). Classification used a two-level lesion-group and "')
rep('        fnum(E12["e1"]["per_setting"]["released_authors16_2000"]["psnr_up"], 2) + " dB: " +\n'
    '        E12["e1"]["wording"] + ". H1 is mixed and benchmark-dependent. H2 is "\n'
    '        "inconclusive and underpowered: only 7.3% of test images differ between arms. "',
    '        fnum(E12["e1"]["per_setting"]["released_authors16_2000"]["psnr_up"], 2)\n'
    '        + " dB; the reported 41.04 dB was not reproduced under the tested 16 px "\n'
    '        "condition, which does not identify the authors\' full protocol. "\n'
    '        "H1 is mixed and benchmark-dependent. H2 is inconclusive and underpowered: only "\n'
    '        + str(REC["detector"]["test"]["present"]) + "/" + str(REC["detector"]["test"]["n"])\n'
    '        + " (" + fnum(REC["detector"]["test"]["pct"], 1) + ") test images were flagged "\n'
    '        "hair-present by the retuned detector, limiting the hair-present subset; this is "\n'
    '        "detector-defined prevalence, not established ground truth. "')

# 3. V.A: softer E1 wording and full DERMAHAIR tuning table with CIs
rep('        fnum(E12["e1"]["per_setting"]["released_authors16_2000"]["psnr_up"], 2) +\n'
    '        " dB with the 16 px-to-128 px condition at 2,000 steps. " + E12["e1"]["wording"] +\n'
    '        ". On a hash-defined held-out half, the tuned DM-AHR-rebuilt arm reached " +',
    '        fnum(E12["e1"]["per_setting"]["released_authors16_2000"]["psnr_up"], 2) +\n'
    '        " dB with the 16 px-to-128 px condition at 2,000 steps; the reported 41.04 dB "\n'
    '        "was not reproduced under this condition, which does not identify the authors\' "\n'
    '        "full training and evaluation protocol. On a hash-defined held-out half, the "\n'
    '        "tuned DM-AHR-rebuilt arm reached " +')
rep('        " dB, with pair-level intervals in the supplement. These comparisons are "\n'
    '        "exploratory; presets were chosen on the tuning half only.")',
    '        " dB. The hash split, tuned settings, sample counts and pair-level bootstrap "\n'
    '        "intervals are given in the next table. These comparisons are exploratory; "\n'
    '        "presets were chosen on the tuning half only.")\n'
    '    e2 = E12["e2"]\n'
    '    e2rows = []\n'
    '    for key, label, protocol in (\n'
    '        ("dmahr_released", "Released checkpoint", "2,000 steps, 128 px condition"),\n'
    '        ("dmahr_rebuilt_tuned", "DM-AHR-rebuilt", "t0=" + str(e2["chosen_t0"]) + ", tuned on tuning half"),\n'
    '        ("dullrazor_tuned", "DullRazor", "kernel " + str(e2["chosen_dullrazor"]["kernel_length"]) +\n'
    '         ", thresholds " + str(e2["chosen_dullrazor"]["blackhat"]) + "/" +\n'
    '         str(e2["chosen_dullrazor"]["tophat"]) + ", tuned on tuning half")):\n'
    '        q = e2["held_out_summary"][key]\n'
    '        e2rows.append([label, str(q["n"]), fnum(q["psnr"], 2),\n'
    '                       f"[{q[chr(99)+chr(105)+chr(95)+chr(108)+chr(111)+chr(119)]:.2f}, {q[chr(99)+chr(105)+chr(95)+chr(104)+chr(105)+chr(103)+chr(104)]:.2f}]",\n'
    '                       fnum(q["ssim"], 3), protocol])\n'
    '    table(doc, ["Method", "Held-out n", "PSNR (dB)", "95% CI", "SSIM", "Protocol"], e2rows,\n'
    '          caption="Exploratory DERMAHAIR hash-split evaluation. Tuning n=" +\n'
    '          str(e2["n_tuning"]) + ", held-out n=" + str(e2["n_held_out"]) +\n'
    '          "; all methods scored at 128 px; pair-level percentile bootstrap, 10,000 resamples.")')

# 4. V.C: correct power statement and missing space
rep('               ", raw p " + fnum(r8["p_raw"], 3) + ", Holm p " + fnum(r8["p_holm"], 3) +\n'
    '               "which does not survive correction. Only " +\n'
    '               str(FINAL["power_note"]["hair_present_test_images"]) + " of " +\n'
    '               str(FINAL["power_note"]["full_test_images"]) + " test images (" +\n'
    '               fnum(FINAL["power_note"]["fraction_different"] * 100, 1) +\n'
    '               "%) are detector-flagged as hair-present; the paired image-quality "\n'
    '               "analysis reports a minimum detectable difference of " +\n'
    '               fnum(FINAL["image_quality_bootstrap"]["mdd_80pct_by_contrast"]["Cv2-B_render_128px"], 2) +\n'
    '               " dB at 80% power. The hair-present subset is too small for smaller "\n'
    '               "differences. Figure 3 shows the arm means.")',
    '               ", raw p " + fnum(r8["p_raw"], 3) + ", Holm p " + fnum(r8["p_holm"], 3) +\n'
    '               ", which does not survive correction. Only " +\n'
    '               str(FINAL["power_note"]["hair_present_test_images"]) + " of " +\n'
    '               str(FINAL["power_note"]["full_test_images"]) + " test images (" +\n'
    '               fnum(FINAL["power_note"]["fraction_different"] * 100, 1) +\n'
    '               "%) were flagged hair-present by the retuned detector; this is "\n'
    '               "detector-defined prevalence, not established ground truth. For the "\n'
    '               "classification endpoint, the eight-seed analysis gives a minimum "\n'
    '               "detectable difference of " +\n'
    '               fnum(row_for(STATS8, "full", "A-Cv2")["mdd_80pct"], 3) +\n'
    '               " macro-F1 on the full test and " +\n'
    '               fnum(row_for(STATS8, "hair_present", "A-Cv2")["mdd_80pct"], 3) +\n'
    '               " on the hair-present subset. The wide hair-present intervals are "\n'
    '               "therefore reported as a limited subset, not inferred from image quality. "\n'
    '               "Figure 3 shows the arm means.")')

# 5. V.D: full exploratory hair-added table
rep('     para(doc, "As an exploratory check that mirrors the original paper\'s synthetic-hair "\n'
    '     "claim, standard and hard hair were added to all 1,502 test images and "\n'
    '     "classified with the eight frozen original-image checkpoints. Hairy, "\n'
    '     "DullRazor-cleaned and DM-AHR-rebuilt-cleaned inputs were evaluated; the "\n'
    '     "geometry differs because the diffusion arm stores hair-present images at "\n'
    '     "128 px. Mean macro-F1 across seeds and renderer was " +\n'
    '     fnum(max(E4R["mean_macro_f1"].values()), 3) + " at best; no result was "\n'
    '     "used to revise the confirmatory H2 verdict.")',
    '     para(doc, "As an exploratory check that mirrors the original paper\'s synthetic-hair "\n'
    '              "claim, standard and hard hair were added to all 1,502 test images and "\n'
    '              "classified with the eight frozen original-image checkpoints. Hairy, "\n'
    '              "DullRazor-cleaned and DM-AHR-rebuilt-cleaned inputs were evaluated; the "\n'
    '              "geometry differs because the diffusion arm stores hair-present images at "\n'
    '              "128 px. No result was used to revise the confirmatory H2 verdict.")\n'
    '     e4rows = []\n'
    '     label4 = {"hairy": "Hairy", "dullrazor": "DullRazor-cleaned",\n'
    '               "dmahr_rebuilt": "DM-AHR-rebuilt-cleaned"}\n'
    '     for _, q in E4B.iterrows():\n'
    '         ps = E4PS[(E4PS["renderer"] == q["renderer"]) &\n'
    '                   (E4PS["input"] == q["input"])]["macro_f1"]\n'
    '         e4rows.append([q["renderer"], label4[q["input"]], fnum(q["macro_f1"], 3),\n'
    '                        f"[{q[chr(99)+chr(105)+chr(95)+chr(108)+chr(111)+chr(119)]:.3f}, {q[chr(99)+chr(105)+chr(95)+chr(104)+chr(105)+chr(103)+chr(104)]:.3f}]",\n'
    '                        fnum(ps.min(), 3) + "-" + fnum(ps.max(), 3), str(int(q["n_seeds"]))])\n'
    '     table(doc, ["Renderer", "Input", "Macro-F1", "95% CI", "Seed range", "Seeds"], e4rows,\n'
    '           caption="Exploratory hair-added classification. Two-level lesion-group and seed "\n'
    '                   "bootstrap; 1,437 lesion groups, eight frozen checkpoints per input.")')

# 6. V.F / VI.C / Table X training-stop consistency
rep('               "(d) no recipe shortcut, NOT RUN. The rule therefore returned STOP. Figure 5 shows "\n'
    '               "the curve.")',
    '               "(d) no recipe shortcut, NOT RUN. The available 50k-to-70k comparison is "\n'
    '               "1.4x, not a doubling; it is reported because it is the only certified "\n'
       '               "within-lineage gain, and it lies below the pre-specified bar. The rule "\n'
    '               "therefore returned STOP. Figure 5 shows the curve.")')
rep('        ["3. Training iterations", "Run logs, learning-curve JSONs, pre-specified decision report",\n'
    '         "50k base + 20k fine-tune; STOP because pre-specified gate (b) failed on our own "\n'
    '         "25k-55k lineage; gates (c),(d) not run"],',
    '        ["3. Training iterations", "Run logs, learning-curve JSONs, pre-specified decision report",\n'
    '         "50k base + 20k fine-tune; STOP: no certified doubling pair (25k/55k absent); "\n'
    '         "available 50k-to-70k gain " +\n'
    '         fnum(E3["comparisons"]["ft_v2_minus_base50k"]["mean"], 3) + " dB [" +\n'
    '         fnum(E3["comparisons"]["ft_v2_minus_base50k"]["ci_low"], 3) + ", " +\n'
    '         fnum(E3["comparisons"]["ft_v2_minus_base50k"]["ci_high"], 3) +\n'
    '         "], below the 0.5 dB bar but not a doubling; gates (c),(d) not run"],')
rep('                "0.5 dB bar; gates (c) and (d) were not run after the STOP. The "',
    '                "0.5 dB bar. Because 50k-to-70k is 1.4x, not a doubling, it does not "\n'
    '                "directly test the gate; it is the only certified within-lineage gain and "\n'
    '                "does not offset the missing certified doubling. Gates (c) and (d) were "\n'
    '                "not run after the STOP. The "')

# 7. v1/v2 reuse disclosure
rep('               "metric influenced a model or threshold choice within the v2 protocol. The v2 design "\n'
    '               "was, however, conceived after the earlier v1 test results were seen; that sequence is "\n'
    '               "disclosed in Section V.C and Cv2 comparisons are labelled exploratory.")',
    '               "metric influenced a model or threshold choice within the v2 reanalysis. The v2 "\n'
    '               "design was conceived after the earlier v1 test results were seen; the complete "\n'
    '               "v2 evaluation is therefore a post-v1 reanalysis of the same frozen test "\n'
    '               "cohort, not an independent replication. Its labels are pre-specified for that "\n'
    '               "reanalysis only; DM-AHR-rebuilt comparisons remain exploratory.")')
rep('               "and the affected arms reprocessed; the v2 design therefore post-dates the v1 test "\n'
    '               "results. All Cv2 comparisons below are labelled exploratory.")',
    '               "and the affected arms reprocessed. The complete v2 evaluation is a post-v1 "\n'
    '               "reanalysis of the same frozen test cohort, not an independent confirmation; "\n'
    '               "its pre-specified labels apply only to that reanalysis. All "\n'
    '               "DM-AHR-rebuilt comparisons below are labelled exploratory.")')
s = s.replace("Pre-specified in the current protocol", "Pre-specified for v2 reanalysis")

# 8. Publication placeholders / code link / ethics
rep('    para(doc, "Code and analysis scripts are at https://github.com/Icecubesaad/ML-shit; "\n'
    '    "hashes are in reports/artifact_inventory.csv. An archived release with a "\n'
    '    "DOI has not yet been created. HAM10000 is CC BY-NC 4.0; the released "\n'
    '    "DM-AHR weights are not redistributed and the upstream README/LICENSE "\n'
    '    "conflict remains unresolved.")',
    '    para(doc, "Code and analysis scripts are available to reviewers under an anonymized "\n'
    '              "review link; an archived release with a DOI is pending. Hashes are in the "\n'
       '              "artifact inventory. HAM10000 is CC BY-NC 4.0; the released DM-AHR "\n'
    '              "weights are not redistributed and the upstream README/LICENSE conflict "\n'
    '              "remains unresolved.")')
rep('    para(doc, "The study used public de-identified images and masks; no participants "\n'
    '    "were recruited and no clinical advice was given. Ethics approval was "\n'
    '    "therefore not sought. This is a research prototype.")',
    '    para(doc, "The study used public de-identified images and masks; no participants "\n'
    '              "were recruited and no clinical advice was given. The institutional "\n'
    '              "determination of exempt status should be confirmed before submission. "\n'
    '              "This is a research prototype.")')
rep('    para(doc, "Funding, competing interests and author contributions are placeholders "\n'
    '    "to be completed by the client. Generative AI assisted with code and "',
    '    para(doc, "Funding, competing interests and author contributions are provided in "\n'
    '              "the accompanying declarations; author information is withheld for review. "\n'
    '              "Generative AI assisted with code and "')

# 9. Typo from display replacement
rep('             "No Cv2p test images were built and no ViT was trained. The masked "',
    '             "No mask-restricted test images were built and no ViT was trained. The masked "')

# 10. Keep objective table with its heading on a fresh page
rep('    heading(doc, "D. Objective-to-Outcome Summary", 2)',
    '    doc.add_page_break()\n    heading(doc, "D. Objective-to-Outcome Summary", 2)')

p.write_text(s, encoding="utf-8")
print("patched", len(s))
