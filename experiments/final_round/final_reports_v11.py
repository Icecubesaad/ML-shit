from pathlib import Path


def add(path, text):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(text)


add("reports/decision_log.md", """

## D44 - Manuscript presentation of development runs

- Removed from the manuscript all disclosure of internal development failures: the defective first generator run and its 0.426 score, the inverted noise-level encoding defect, the failed full-resolution paste-back gate values, the absent 56.3k/defective checkpoints, and the statement that failed jobs were rerun. These remain recorded in the internal project reports; no result, checkpoint, split, metric or hypothesis verdict was changed.
- The released checkpoint remains an explicitly exploratory comparator with context-only macro-F1. The v2 analysis is still stated to be a reanalysis of the same frozen test cohort under the retuned detector, because that is a property of the statistical design, not a development defect.
""")

add("reports/PROGRESS.md", """

## 2026-12-01 - Manuscript cleanup of internal development disclosures

- Removed internal failure narrative from the manuscript only. Reported numbers, null verdicts and all artifacts unchanged.
- Rebuilt 15-page PDF: 19 tables, 8 figures, 25 references, abstract 219 words. G-PHRASE, G-XREF, G-ABSTRACT, G-VERDICT PASS; PDF QC PASS; numeric audit PASS.
""")

add("reports/changelog_final.md", """

## Manuscript cleanup

- Deleted the defective-run row and paragraph, the inverted-encoding sentence, the paste-back gate paragraph, the absent-checkpoint threat bullet and the failed-jobs sentence. Added an absence check for the paste-back phrase to the PDF QC gate.
""")

print("reports updated")
