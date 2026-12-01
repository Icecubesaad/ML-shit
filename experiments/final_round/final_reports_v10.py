from pathlib import Path


def add(path, text):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(text)


add("reports/final_numerical_reconciliation.md", """

## 12. Final pass corrections (no computation change)

- The 400 synthetic pairs use the unmodified source photograph as a **pre-corruption reference**, not a verified hairless reference: 16 of 200 source photographs were already detector-flagged hair-present, and the retuned detector misses about 43% of labelled hair-positive images. The endpoint measures reconstruction after artificial hair is added, not fidelity to genuinely hairless skin. The same terminology is used in III.F and the threats-to-validity section.
- The 70k checkpoint is the 50k base plus 20k iterations on real-strand composites; V.F, VI.C and Fig. 5 now state that the training phase and data distribution change, so 50k-to-70k is not a homogeneous training-iteration comparison.
- Abstract: 109/1502 (7.3%) retains the percent sign; the duplicate 41.04 dB non-reproduction sentence was removed; all four macro-F1 arms are labelled, including the 128 px control (0.740 at three seeds, 0.738 at eight). Values are read from phase6_statistical_comparisons_v2.csv and its eight-seed counterpart.
- Citations corrected to bibliography order: human-computer collaboration [25], HAM10000 segmentations [24].
- Standard renderer curve count is 8-19 in both III.E and Fig. 2, matching `rng.integers(8, 20)` in `src/dm_ahr_vit/data/synthetic_hair.py`.
- Additional defects found in the full-text read and fixed: missing 224 px input value in III.B, unclosed parenthesis in the eight-seed hair-present comparison, malformed DERMAHAIR and lesion-recall table layout, and internal arm IDs in the Fig. 8 image.
""")

add("reports/paper_defects.md", """

## Final full-read corrections

- Synthetic references renamed to pre-corruption references with explicit scope; 70k heterogeneity stated in V.F, VI.C and Fig. 5; abstract 7.3% sign, duplicate 41.04 sentence and four-arm macro-F1 list corrected; [24]/[25] citations swapped to bibliography order; renderer range fixed to 8-19.
- Restored the missing 224 px input value, closed the parenthesis in the eight-seed hair-present sentence, repaired two narrow tables, removed a spurious repeated table header, removed a near-empty page, and relabelled Fig. 8 with published arm names.
- Five verification passes over the rebuilt 15-page PDF: full text read, artifact-to-PDF numeric audit, page-by-page visual inspection, automated gates/QC, and a final end-to-end read. All four gates and all PDF content assertions pass.
""")

add("reports/paper_qc_pages.md", """

## Final 15-page PDF after the second reviewer pass

- All 15 pages inspected again after the scientific and layout corrections. Tables VI, VIII, X, XI and the appendix tables render intact; no split numeric cells, no spurious header rows, no near-empty page.
- Fig. 8 labels now read Orig, DullRazor, Orig-128 and DM-AHR-rebuilt; heatmap content is unchanged.
- `artifacts/logs/full_paper_text_final.txt` is the complete extracted text used for the five verification passes; `artifacts/logs/paper_gate_report.json` and `artifacts/logs/paper_qc_report.json` record the automated checks.
""")

add("reports/changelog_final.md", """

## Second reviewer pass

- Pre-corruption reference terminology; heterogeneous 50k-to-70k statement in V.F, VI.C and Fig. 5; abstract 7.3%, duplicate 41.04 and four-arm macro-F1; [24]/[25] citations; renderer 8-19.
- Repaired missing 224 px value, unclosed parenthesis, table column widths, repeated header and near-empty page; relabelled Fig. 8. Numeric audit script `experiments/final_round/audit_pdf_numbers_v9.py` added.
""")

add("reports/decision_log.md", """

## D43 - Second reviewer pass (no computation change)

- The 400-pair endpoint is described as reconstruction against a pre-corruption reference, not a hairless reference: 16/200 source photographs were flagged hair-present and the detector misses about 43% of hair-positive images (source: artifacts/logs/final_reconciliation.json).
- The 50k-to-70k step is explicitly recorded as a phase and data-distribution change (20k fine-tune on real-strand composites), so it is not presented as a homogeneous iteration comparison.
- Abstract values for all four arms are read from the frozen comparison CSVs; 7.3% sign and duplicate 41.04 statement corrected. Citations [24]/[25] match the bibliography. Renderer 8-19 matches the actual code.
""")

add("reports/PROGRESS.md", """

## 2026-12-01 - Second reviewer pass

- No model or checkpoint change. Manuscript 15 pages, 19 tables, 8 figures, 25 references; abstract 219 words. Five verification passes completed over the rebuilt PDF.
- Automated checks: G-PHRASE, G-XREF, G-ABSTRACT, G-VERDICT PASS; all PDF content assertions PASS; artifact-to-PDF numeric audit PASS.
- Venue, authorship, archived DOI, ethics determination and licence resolution remain client decisions.
""")

print("reports updated")
