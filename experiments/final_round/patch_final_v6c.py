"""Third part: abstract, comparison-table labelling, evidence tables, structure."""
from pathlib import Path

p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")
LINES = s.split("\n")


def rep_mark(first, new, last=None):
    global s, LINES
    if "\n" in first:
        parts = [ln.strip() for ln in first.strip().split("\n")]
        hits = [i for i in range(len(LINES) - len(parts) + 1)
                if all(parts[k] in LINES[i + k] for k in range(len(parts)))]
        assert len(hits) == 1, (len(hits), first[:110])
        i0 = hits[0]
        span = len(parts) - 1
    else:
        hits = [i for i, ln in enumerate(LINES) if first in ln]
        assert len(hits) == 1, (len(hits), first[:110])
        i0 = hits[0]
        span = 0
    i1 = i0 + span if last is None else next((i for i in range(i0, len(LINES)) if last in LINES[i]), None)
    assert i1 is not None, last
    base = LINES[i0][:len(LINES[i0]) - len(LINES[i0].lstrip())]
    out = []
    for ln in new.strip("\n").split("\n"):
        k = len(ln) - len(ln.lstrip("@"))
        out.append(base + "    " * (k - 1) + ln[k:].lstrip() if k else ln)
    LINES[i0:i1 + 1] = out
    s = "\n".join(LINES)


def fam(comp):
    if "Cv2" in comp or "Creleased" in comp or "released" in comp:
        return "Exploratory"
    if comp in ("A-B", "A-Astar", "B-hairy", "Cv2-hairy"):
        return "Pre-specified"
    return "Exploratory"


# 1. Abstract: <=250 words, one statement of each verdict
rep_mark('    abs_text = (',
         '@    abs_text = (\n'
         '@        "Dermoscopic hair removal is often assumed to improve automated lesion "\n'
         '@        "classification. We compared original images, classical DullRazor removal and a "\n'
         '@        "rebuilt DM-AHR diffusion remover on a lesion-grouped 70/15/15 split of 10,015 "\n'
         '@        "HAM10000 images with a 128 px geometry control. A hair detector retuned on "\n'
         '@        "independent data had held-out specificity 0.923 and sensitivity 0.570 (old "\n'
         '@        "detector 1.000 and 0.038). Classification used a two-level lesion-group and "\n'
         '@        "seed bootstrap with Holm correction. Full-test macro-F1 was 0.751, 0.732 and "\n'
         '@        "0.721 for the three conditions; no cleaned arm improved significantly. On "\n'
         '@        "synthetic pairs DullRazor exceeded the rebuilt diffusion arm by 2.63 dB at 128 "\n'
         '@        "px, while the released checkpoint reached 35.24 dB on DERMAHAIR against "\n'
         '@        "25.34 dB for the rebuilt arm, and under the authors\' 16 px condition reached " +\n'
         '@        fnum(E12["e1"]["per_setting"]["released_authors16_2000"]["psnr_up"], 2) + " dB: " +\n'
         '@        E12["e1"]["wording"] + ". H1 is mixed and benchmark-dependent. H2 is "\n'
         '@        "inconclusive and underpowered: only 7.3% of test images differ between arms. "\n'
         '@        "H3 is not testable here because primary Grad-CAM was excluded and the remaining "\n'
         '@        "maps were struck by seed spread. The published 41.04 dB was not reproduced "\n'
         '@        "under our condition. A pre-specified rule returned STOP. Research prototype only."\n'
         '@    )',
         '    )')

# 2. Table VIII: family and raw-p columns
rep_mark('    lines = []',
         '@    lines = []\n'
         '@    def _fam(comp):\n'
         '@        return "Exploratory" if ("Cv2" in comp or "released" in comp) else "Pre-specified in the current protocol"\n'
         '@    for sub in ("full", "hair_present"):',
         '    for sub in ("full", "hair_present"):')
rep_mark('                lines.append([sub, comp, f"{r[\'difference\']:+.3f}",',
         '@                lines.append([sub, comp, _fam(comp), f"{r[\'difference\']:+.3f}",\n'
         '@                              f"[{r[\'ci_low\']:+.3f}, {r[\'ci_high\']:+.3f}]",\n'
         '@                              fnum(r["p_raw"], 3), fnum(r["p_holm"], 3)])')
rep_mark('    table(doc, ["Subset", "Comparison", "Difference", "95% CI", "Holm p"], lines,\n'
         '          caption="Three-seed comparisons including 128 px controls. No Holm-adjusted p is below 0.05.")',
         '@    table(doc, ["Subset", "Comparison", "Family", "Difference", "95% CI", "p raw", "Holm p"], lines,\n'
         '@          caption="Three-seed comparisons with family and unadjusted p. No Holm-adjusted p is below 0.05.")')

# 3. Table XII (eight-seed A* controls) and XIII (eight-seed planned comparisons)
rep_mark('        arows.append([q["subset"], q["comparison"], "{:+.3f}".format(q["difference"]),\n'
         '                      "[{:+.3f}, {:+.3f}]".format(q["ci_low"], q["ci_high"]),\n'
         '                      fnum(q["p_raw"], 3), fnum(q["p_holm"], 3)])',
         '@        arows.append([q["subset"], q["comparison"],\n'
         '@                      "Exploratory" if "Cv2" in q["comparison"] else "Pre-specified in the current protocol",\n'
         '@                      "{:+.3f}".format(q["difference"]),\n'
         '@                      "[{:+.3f}, {:+.3f}]".format(q["ci_low"], q["ci_high"]),\n'
         '@                      fnum(q["p_raw"], 3), fnum(q["p_holm"], 3)])')
rep_mark('    table(doc, ["Subset", "Comparison", "Diff.", "95% CI", "p raw", "Holm p"], arows,',
         '@    table(doc, ["Subset", "Comparison", "Family", "Diff.", "95% CI", "p raw", "Holm p"], arows,')
rep_mark('                rows8.append([s, comp, f"{r[\'difference\']:+.3f}",\n'
         '                              f"[{r[\'ci_low\']:+.3f}, {r[\'ci_high\']:+.3f}]",\n'
         '                              fnum(r["p_raw"], 3), fnum(r["p_holm"], 3)])',
         '@                rows8.append([s, comp, _fam(comp), f"{r[\'difference\']:+.3f}",\n'
         '@                              f"[{r[\'ci_low\']:+.3f}, {r[\'ci_high\']:+.3f}]",\n'
         '@                              fnum(r["p_raw"], 3), fnum(r["p_holm"], 3)])')
rep_mark('    table(doc, ["Subset", "Comparison", "Diff.", "95% CI", "p raw", "Holm p"], rows8,\n'
         '          caption="Planned comparisons over eight seeds. Source: phase6_statistical_comparisons_v2_8seed.csv.")',
         '@    table(doc, ["Subset", "Comparison", "Family", "Diff.", "95% CI", "p raw", "Holm p"], rows8,\n'
         '@          caption="Eight-seed comparisons with family labels; all DM-AHR-rebuilt rows are exploratory.")')

# 4. Appendix C: family and raw-p columns
rep_mark('                qrows.append([label, comp, f"{r[\'difference\']:+.2f}",\n'
         '                              f"[{r[\'ci_low\']:+.2f}, {r[\'ci_high\']:+.2f}]", fnum(r["p_holm"], 4)])',
         '@                qrows.append([label, comp, r["family"], f"{r[\'difference\']:+.2f}",\n'
         '@                              f"[{r[\'ci_low\']:+.2f}, {r[\'ci_high\']:+.2f}]",\n'
         '@                              fnum(r["p_raw"], 4), fnum(r["p_holm"], 4)])')
rep_mark('    table(doc, ["Policy", "Comparison", "PSNR diff. (dB)", "95% CI", "Holm p"], qrows,',
         '@    table(doc, ["Policy", "Comparison", "Family", "PSNR diff. (dB)", "95% CI", "p raw", "Holm p"], qrows,')

# 5. Remove cost and artifact-index appendices from the manuscript
rep_mark('    heading(doc, "APPENDIX D. COST SUMMARY")',
         '@    # Cost summary and artifact index moved to the supplement.',
         '        para(doc, "- " + t, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)')

p.write_text("\n".join(LINES), encoding="utf-8")
print("part 3 patched")
