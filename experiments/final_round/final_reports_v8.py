from pathlib import Path

def add(path, text):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(text)

add("reports/final_numerical_reconciliation.md", """

## 11. Final reconciliation after reviewer pass

- Abstract detector statistics now follow the held-out artifact: old specificity 0.038 / sensitivity 1.000; retuned specificity 0.923 / sensitivity 0.570.
- Abstract and Methods V.C state 109/1502 (7.3%) as detector-flagged hair-present prevalence, not as the fraction of images differing between every arm; Orig-128 changes geometry for the whole test split.
- Table X, V.F, VI.C and Fig. 5 agree: 25k/55k checkpoints absent; only certified within-lineage gain is 50k-to-70k = 0.479 [0.183, 0.770] dB at 1.4x, below the 0.5 dB bar but not a doubling; STOP is procedural.
- Classification power now uses `phase6_statistical_comparisons_v2_8seed.csv`: MDD 0.054 macro-F1 full test, 0.165 hair-present; the 0.01 dB image-quality statement was removed.
- DERMAHAIR tuning table added with n=344 held-out pairs and pair-level bootstrap CIs; E1 wording softened to “not reproduced under the tested 16 px condition”.
- Hair-added classification table added with macro-F1, 95% CI and seed range for all six renderer/input cells.
- v2 comparisons explicitly labelled post-v1 reanalysis of the same frozen test cohort; family labels shortened to “Pre-spec. v2 reanalysis”.
""")

add("reports/paper_defects.md", """

## Final reviewer-pass fixes

- Detector order corrected; 7.3% wording corrected; Table X/Fig.5/VI.C/V.F reconciled; classification power corrected; DERMAHAIR intervals and hair-added breakdown added; v1/v2 reuse clarified.
- Real GitHub URL, funding/authorship placeholders and assumed ethics exemption removed from the manuscript; anonymized availability and pending ethics determination stated; declarations retained in a client-facing file.
- Missing spaces and display typos fixed; dense three-seed comparison table moved to supplement S13; confusion matrices added to supplement S12; objective table kept with heading on a fresh page.
""")

add("reports/paper_qc_pages.md", """

## Final 15-page PDF

- All pages re-inspected after the reviewer pass. Gates G-PHRASE, G-XREF, G-ABSTRACT and G-VERDICT PASS; all PDF content assertions PASS.
- Supplement is 8 pages with S12 confusion matrices and S13 three-seed comparisons.
""")

add("reports/changelog_final.md", """

## Reviewer-pass changelog

- Fixed detector-statistic order, 7.3% interpretation, training-stop consistency across abstract/Table X/V.F/VI.C/Fig.5, classification-power endpoint, DERMAHAIR intervals, hair-added table and v1/v2 reanalysis language.
- Removed identity-bearing code link and manuscript placeholders; added anonymized availability and ethics-determination language; moved dense tables to an 8-page supplement with confusion matrices.
""")

print("reports updated")
