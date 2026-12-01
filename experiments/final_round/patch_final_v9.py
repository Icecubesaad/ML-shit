import re
from pathlib import Path

p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")


def rep(old, new, count=1):
    """Match lines flexibly on indentation; keep new text's relative indent."""
    global s
    old_lines = old.rstrip("\n").split("\n")
    pat = r"[ \t]*\n[ \t]*".join(re.escape(ln.strip()) for ln in old_lines)
    hits = list(re.finditer(pat, s))
    assert len(hits) == count, (len(hits), old[:160])
    for m in reversed(hits):
        line_start = s.rfind("\n", 0, m.start()) + 1
        base = re.match(r"[ \t]*", s[line_start:]).group(0)
        new_lines = new.rstrip("\n").split("\n")
        nb = len(new_lines[0]) - len(new_lines[0].lstrip())
        repl = []
        for ln in new_lines:
            rel = max(0, (len(ln) - len(ln.lstrip())) - nb)
            repl.append(base + " " * rel + ln.lstrip())
        s = s[:m.start()] + "\n".join(repl) + s[m.end():]


# 1. Abstract: four labelled arms incl. 128 px control; one 41.04 statement; 7.3%
rep('    "seed bootstrap with Holm correction. Full-test macro-F1 was 0.751, 0.732 and "\n'
    '    "0.721 for the three conditions; no cleaned arm improved significantly. On "\n',
    '    "seed bootstrap with Holm correction. Full-test macro-F1 (three seeds) was "\n'
    '    _arm_mean(STATS, "A") + " (original), " + _arm_mean(STATS, "B") +\n'
    '    " (DullRazor), " + _arm_mean(STATS, "Cv2") + " (DM-AHR-rebuilt) and " +\n'
    '    _arm_mean(STATS, "Astar") + " (128 px control); the eight-seed control "\n'
    '    "was " + _arm_mean(STATS8, "Astar") + ". No cleaned arm improved "\n'
    '    "significantly. On "\n')

rep('    + " (" + fnum(REC["detector"]["test"]["pct"], 1) + ") test images were flagged "\n',
    '    + " (" + fnum(REC["detector"]["test"]["pct"], 1) + "%) test images were "\n'
    '    "flagged "\n')

rep('    "maps were struck by seed spread. The published 41.04 dB was not reproduced "\n'
    '    "under our condition. A pre-specified rule returned STOP. Research prototype only."\n',
    '    "maps were struck by seed spread. A pre-specified rule returned STOP. "\n'
    '    "Research prototype only."\n')

# Add the artifact-backed arm-mean helper just before the abstract.
rep('    # Abstract\n    heading(doc, "Abstract", 2)\n',
    '    def _arm_mean(df, arm):\n'
    '        for comp in ("A-B", "A-Cv2", "A-Astar", "B-Cv2", "Cv2-Astar"):\n'
    '            r = df[(df["subset"] == "full") & (df["comparison"] == comp)]\n'
    '            if r.empty:\n'
    '                continue\n'
    '            for side in ("a", "b"):\n'
    '                if r[f"arm_{side}"].iloc[0] == arm:\n'
    '                    return fnum(r[f"arm_{side}_mean"].iloc[0], 3)\n'
    '        return "n/a"\n'
    '\n'
    '    # Abstract\n    heading(doc, "Abstract", 2)\n')

# 2. Bibliography: [24] = segmentations, [25] = human-computer collaboration.
rep('              "accuracy [24]. Vision Transformers (ViTs) were introduced for general image "\n',
    '              "accuracy [25]. Vision Transformers (ViTs) were introduced for general image "\n')
rep('    para(doc, "Lesion masks came from the HAM10000 segmentation release [25]. "\n',
    '    para(doc, "Lesion masks came from the HAM10000 segmentation release [24]. "\n')

# 3. Renderer curve count: code uses rng.integers(8, 20) => 8..19 inclusive.
rep('           "The standard renderer draws 8-20 seeded dark or light curves; the hard renderer draws "\n',
    '           "The standard renderer draws 8-19 seeded dark or light curves; the hard renderer draws "\n')

# 4. "clean reference" -> "pre-corruption reference" with explicit scope.
rep('    "raw photograph is the clean reference; no natural hairless pair exists. "\n',
    '    "raw photograph is the pre-corruption reference: the image before artificial "\n'
    '    "hair was added, not a verified hairless image. Of these " +\n'
    '    str(REC["synthetic_hair_overlap"]["synthetic_photos"]) +\n'
    '    " source photographs, " + str(REC["synthetic_hair_overlap"]["overlap"]) +\n'
    '    " were already flagged hair-present by the retuned detector, which misses "\n'
    '    "about 43% of labelled hair-positive images, so the references are not "\n'
    '    "necessarily hair-free. This endpoint measures reconstruction against the "\n'
    '    "original photograph after artificial hair is added; it does not establish "\n'
    '    "fidelity against genuinely hairless skin. "\n')

rep('               "structural similarity (SSIM) and LPIPS against paired clean references. Explanation "\n',
    '               "structural similarity (SSIM) and LPIPS against paired pre-corruption "\n'
    '               "reference images. Explanation "\n')

rep('        "Image-quality evidence uses synthetic hair on clean photographs; natural "\n',
    '        "Image-quality evidence uses synthetic hair on pre-corruption photographs; "\n'
    '        "natural "\n')
rep('        "about 43% of labelled hair-positive images, so clean targets are contaminated.",\n',
    '        "about 43% of labelled hair-positive images, so pre-corruption targets can "\n'
    '        "contain hair.",\n')
rep('               "clean generator targets were re-selected from images flagged hair-absent "\n',
    '               "generator targets were re-selected from images flagged hair-absent "\n')
rep('               "images pass through unflagged, contaminating the clean-reference pool. "\n',
    '               "images pass through unflagged, contaminating the hair-absent reference "\n'
    '               "pool. "\n')
rep('    "iterations on real-strand composites whose targets and clean sources both came "\n',
    '    "iterations on real-strand composites whose targets and hair-absent sources both "\n'
    '    "came "\n')

# 5. Heterogeneous 50k -> 70k step: phase and data distribution changed.
rep('               "(d) no recipe shortcut, NOT RUN. The available 50k-to-70k comparison is "\n',
    '               "(d) no recipe shortcut, NOT RUN. The 70k snapshot is the 50k base "\n'
    '               "continued for 20,000 iterations on real-strand composites drawn from "\n'
    '               "the train split; the training phase and data distribution therefore "\n'
    '               "differ from the base run, so this is not a homogeneous training-iteration "\n'
    '               "comparison. The available 50k-to-70k comparison is "\n')

rep('     "Validation-only partial-noise gain at three available snapshots, all "\n'
    '     "re-scored in fp32 with 95% bootstrap intervals. No trend line to the "\n'
    '     "released checkpoint is implied.")\n',
    '     "Validation-only partial-noise gain at three available snapshots, all "\n'
    '     "re-scored in fp32 with 95% bootstrap intervals. The 70k point is a 20k "\n'
    '     "fine-tune of the 50k base on real-strand composites, so the 50k-to-70k "\n'
    '     "step changes phase and data as well as iteration count. No trend line to "\n'
    '     "the released checkpoint is implied.")\n')

rep('                "re-scored in fp32 on the same validation pairs. The 25k and 55k checkpoints "\n',
    '                "re-scored in fp32 on the same validation pairs. The 70k point is a "\n'
    '                "20k fine-tune of the 50k base on real-strand composites, not more "\n'
    '                "iterations of the same run; both the training phase and the data "\n'
    '                "distribution changed. The 25k and 55k "\n')

# 6. Unclosed parenthesis in the eight-seed hair-present sentence.
rep('              ", raw p " + fnum(r8["p_raw"], 3) + ", Holm p " + fnum(r8["p_holm"], 3) +\n'
    '              ", which does not survive correction. Only " +\n',
    '              ", raw p " + fnum(r8["p_raw"], 3) + ", Holm p " + fnum(r8["p_holm"], 3) +\n'
    '              "), which does not survive correction. Only " +\n')

# 7. Blank image size in the ViT recipe and raw float ratio.
rep('    "fixed seven-class head. The recipe came from configs/vit.json: " +\n'
    '    " px input, AdamW with learning rate " +\n',
    '    "fixed seven-class head. The recipe came from configs/vit.json: " +\n'
    '    str(VIT_CFG["image_size"]) + " px input, AdamW with learning rate " +\n')
rep('    str(VIT_CFG["augmentation"]["random_resized_crop_ratio"]) + "), "\n',
    '    str([round(float(x), 4) for x in VIT_CFG["augmentation"]["random_resized_crop_ratio"]]) + "), "\n')

# 8. DERMAHAIR table: short headers and column widths that do not split words.
rep('    table(doc, ["Method", "Held-out n", "PSNR (dB)", "95% CI", "SSIM", "Protocol"], e2rows,\n'
    '          widths=[1.15, 0.55, 0.6, 0.85, 0.5, 1.8],\n'
    '          caption="Exploratory DERMAHAIR hash-split evaluation. Tuning n=" +\n',
    '    table(doc, ["Method", "n", "PSNR", "95% CI", "SSIM", "Protocol"], e2rows,\n'
    '          widths=[1.3, 0.35, 0.6, 1.0, 0.5, 2.0],\n'
    '          caption="Exploratory DERMAHAIR hash-split evaluation; PSNR in dB. Tuning n=" +\n')

# 9. Only long tables repeat their header on a new page; short tables were
#    rendering a spurious empty header row at a column boundary.
rep('    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))\n',
    '    if len(rows) >= 8:\n'
    '        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))\n')

p.write_text(s, encoding="utf-8")
print("patched v9", len(s))
