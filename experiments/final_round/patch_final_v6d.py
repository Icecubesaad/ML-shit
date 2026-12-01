"""Fourth part: new evidence tables, declarations, objective table, references."""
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
        i0 = hits[0]; span = len(parts) - 1
    else:
        hits = [i for i, ln in enumerate(LINES) if first in ln]
        assert len(hits) == 1, (len(hits), first[:110])
        i0 = hits[0]; span = 0
    i1 = i0 + span if last is None else next((i for i in range(i0, len(LINES)) if last in LINES[i]), None)
    assert i1 is not None, last
    base = LINES[i0][:len(LINES[i0]) - len(LINES[i0].lstrip())]
    out = []
    for ln in new.strip("\n").split("\n"):
        k = len(ln) - len(ln.lstrip("@"))
        out.append(base + "    " * (k - 1) + ln[k:].lstrip() if k else ln)
    LINES[i0:i1 + 1] = out
    s = "\n".join(LINES)


# 1. E1 and E2 results after the DERMAHAIR comparison
rep_mark('"The three excluded pairs have pixel-identical hairy and clean references "',
         '@        "The three excluded pairs have pixel-identical hairy and clean references "\n'
         '@        "(undefined PSNR); the same IDs were removed from all rows above. "\n'
         '@        "In a separate authors\'-condition experiment, the released checkpoint reached " +\n'
         '@        fnum(E12["e1"]["per_setting"]["released_authors16_2000"]["psnr_up"], 2) +\n'
         '@        " dB with the 16 px-to-128 px condition at 2,000 steps. " + E12["e1"]["wording"] +\n'
         '@        ". On a hash-defined held-out half, the tuned DM-AHR-rebuilt arm reached " +\n'
         '@        fnum(E12["e2"]["held_out_summary"]["dmahr_rebuilt_tuned"]["psnr"], 2) +\n'
         '@        " dB and the tuned DullRazor arm " +\n'
         '@        fnum(E12["e2"]["held_out_summary"]["dullrazor_tuned"]["psnr"], 2) +\n'
         '@        " dB, with pair-level intervals in the supplement. These comparisons are "\n'
         '@        "exploratory; presets were chosen on the tuning half only.")',
         'is descriptive and is not combined with the 704-pair figures.")')

# 2. E4 results before explainability
rep_mark('    figure(doc, FIGS / "v2_classification.png",',
         '@    figure(doc, FIGS / "v2_classification.png",\n'
         '@           "Macro-F1 by arm, full test and hair-present subset, three seeds.")\n'
         '@heading(doc, "D. Exploratory Hair-Added Classification", 2)\n'
         '@para(doc, "As an exploratory check that mirrors the original paper\'s synthetic-hair "\n'
         '@         "claim, standard and hard hair were added to all 1,502 test images and "\n'
         '@         "classified with the eight frozen original-image checkpoints. Hairy, "\n'
         '@         "DullRazor-cleaned and DM-AHR-rebuilt-cleaned inputs were evaluated; the "\n'
         '@         "geometry differs because the diffusion arm stores hair-present images at "\n'
         '@         "128 px. Mean macro-F1 across seeds and renderer was " +\n'
         '@         fnum(max(E4R["mean_macro_f1"].values()), 3) + " at best; no result was "\n'
         '@         "used to revise the confirmatory H2 verdict.")\n'
         'heading(doc, "D. Explainability", 2)')

# 3. Proposal alignment / objective-to-outcome table in Discussion
rep_mark('heading(doc, "D. Threats to Validity", 2)',
         '@heading(doc, "D. Objective-to-Outcome Summary", 2)\n'
         '@table(doc, ["Original objective", "What was done", "Outcome"], [\n'
         '@    ["DM-AHR preprocessing", "Reproduction audit and authors\'-condition test",\n'
         '@     "Published 41.04 dB not reproduced at 128 px; " + E12["e1"]["wording"]],\n'
         '@    ["ViT classification", "Matched four-arm experiment, eight seeds",\n'
         '@     "No Holm-significant improvement; H2 inconclusive and underpowered"],\n'
         '@    ["Grad-CAM and rollout", "Lesion overlap, shifted control, border pilot",\n'
         '@     "H3 not testable here; rollout only descriptive"]])\n'
         '@heading(doc, "D. Threats to Validity", 2)')

# 4. Expanded threats
rep_mark('        "Image-quality evidence uses synthetic hair on clean photographs; natural hair removal lacks paired references.",',
         '@        "Image-quality evidence uses synthetic hair on clean photographs; natural "\n'
         '@        "hair removal lacks paired references and the renderers were tuned on the "\n'
         '@        "same detector family used to select hair-present images.",\n'
         '@        "Only " + fnum(FINAL["power_note"]["fraction_different"] * 100, 1) +\n'
         '@        "% of test images differ between arms; the detector misses about 43% of "\n'
         '@        "labelled hair-positive images, so clean targets are contaminated.",\n'
         '@        "Early stopping left the learning rate at about " +\n'
         '@        fnum(FINAL["training_schedule"]["lr_fraction_at_median_stop"] * 100, 0) +\n'
         '@        "% of peak; results may depend on the short schedule.",\n'
         '@        "A single dataset (HAM10000) and a single lesion-mask source were used; "\n'
         '@        "stored image geometry differs between the original and 128 px arms.",',
         '        "Image-quality evidence uses synthetic hair on clean photographs; natural hair removal lacks paired references.",')

# 5. Mask citation [25] in Methods
rep_mark('    para(doc, "Groups were formed by merging lesion identifiers with 21 confirmed near-duplicate "',
         '@    para(doc, "Lesion masks came from the HAM10000 segmentation release [25]. "\n'
         '@              "Groups were formed by merging lesion identifiers with 21 confirmed near-duplicate "',
         '    para(doc, "Groups were formed by merging lesion identifiers with 21 confirmed near-duplicate "')

# 6. New reference [25]
rep_mark('    "Tschandl, P.; Rinner, C.; Apalla, Z.;',
         '@    "Tschandl, P.; et al. HAM10000 segmentations. Harvard Dataverse, doi:10.7910/DVN/DBW86T.",\n'
         '@    "Tschandl, P.; Rinner, C.; Apalla, Z.;',
         '    "Tschandl, P.; Rinner, C.; Apalla, Z.;')

# 7. Declarations at the end of the main paper
rep_mark('    OUT.parent.mkdir(parents=True, exist_ok=True)',
         '@    heading(doc, "DATA AND CODE AVAILABILITY")\n'
         '@    para(doc, "Code and analysis scripts are at https://github.com/Icecubesaad/ML-shit; "\n'
         '@              "hashes are in reports/artifact_inventory.csv. An archived release with a "\n'
         '@              "DOI has not yet been created. HAM10000 is CC BY-NC 4.0; the released "\n'
         '@              "DM-AHR weights are not redistributed and the upstream README/LICENSE "\n'
         '@              "conflict remains unresolved.")\n'
         '@    heading(doc, "ETHICS")\n'
         '@    para(doc, "The study used public de-identified images and masks; no participants "\n'
         '@              "were recruited and no clinical advice was given. Ethics approval was "\n'
         '@              "therefore not sought. This is a research prototype.")\n'
         '@    heading(doc, "FUNDING, CONFLICTS, CONTRIBUTIONS AND AI DISCLOSURE")\n'
         '@    para(doc, "Funding, competing interests and author contributions are placeholders "\n'
         '@              "to be completed by the client. Generative AI assisted with code and "\n'
         '@              "drafting; all results were produced by committed scripts and verified "\n'
         '@              "against artifacts. The target venue\'s AI-text policy must be checked.")\n'
         '@    OUT.parent.mkdir(parents=True, exist_ok=True)\n    doc.save(str(OUT))',
         '    doc.save(str(OUT))')

p.write_text("\n".join(LINES), encoding="utf-8")
print("part 4 patched")
