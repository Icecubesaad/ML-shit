from pathlib import Path

ROOT = Path(".")
def append(path, text):
    p = ROOT / path
    with p.open("a", encoding="utf-8") as f:
        f.write(text)

append("reports/final_numerical_reconciliation.md", """

## 10. Final submission-ready experiments

- E1: authors' 16 px-to-128 px condition at 2,000 steps gave PSNR 23.4997 dB, SSIM 0.6946 and LPIPS 0.5746 on 704 pairs, versus 35.2399 dB for the 128 px condition. Pre-stated rule selected "published protocol cannot be the 16 px pipeline" (below 35.24 dB, not within 2 dB of 41.04).
- E2: hash split 360 tuning / 344 held-out pairs. Chosen Cv2 t0=1000; chosen DullRazor kernel 11, thresholds 24/24 at 128 px. Held-out PSNR: released 35.5238 [35.0978, 35.9539], DM-AHR-rebuilt 26.0457 [25.3812, 26.6934], DullRazor 25.8161 [25.2000, 26.4557] dB. The latter two intervals overlap.
- E3: certified from existing fp32 per-pair outputs; 25k/55k checkpoints absent (documented deviation). Gate (b) FAIL: 50k-to-70k gain 0.4794 [0.1832, 0.7704] dB, below the 0.5 dB bar; verdict STOP, not executed.
- E4: exploratory hair-added classification on all 1,502 test images, eight Orig checkpoints. Standard renderer: hairy 0.7136, DullRazor 0.7138, DM-AHR-rebuilt 0.6910. Hard renderer: hairy 0.6093, DullRazor 0.7047, DM-AHR-rebuilt 0.6648. Two-level bootstrap CIs and per-seed paired differences in `reports/final_round/e4_bootstrap.csv` and `e4_paired_differences.csv`. Confirmatory H2 unchanged.
- E5: 197-image tuning sweep over coverage thresholds {0.01, 0.04, 0.08, 0.12, 0.20}; chosen 0.12. Held-out old detector sensitivity 1.000 / specificity 0.038; retuned sensitivity 0.570 / specificity 0.923. Fig. 7 masks confirmed as dataset annotations, not detector output.
- Spend: E1+E2 measured 5,787.21 GPU-s; E4 measured 1,667.35 GPU-s; at $0.000694/s this is $5.17, within the $8 cap. XAI overlay GPU seconds were not recorded in an artifact and are not costed.
""")

append("reports/paper_defects.md", """

## Final submission-ready fixes (this round)

- III.C now reports the retuned detector's sensitivity falling from 1.000 to 0.570, states the grid-search objective, and distinguishes clean targets (hair-absent flags) from hairy sources (hair-present flags); model weights unchanged.
- Labelling unified: all DM-AHR-rebuilt and released rows are exploratory, original/original-128 rows pre-specified; family and raw-p columns added to comparison tables.
- Fig. 5 redrawn from certified fp32 snapshots with error bars and one precision; VI.C no longer mixes precision or implies a released trend.
- Fig. 7 masks verified from the generating code as dataset annotations; rebuilt figure shows annotations beside detector masks.
- Unsupported "left strands largely intact" claim removed; "largest masking drop" tempered to point estimate with overlapping CI. Off-centre numbers now also in a supplement table.
- AdamW, learning rate at stopping (89% of peak, median 25 epochs), bootstrap unit, selection rules and power paragraph added.
- Process-leak sentences and internal IDs removed from manuscript text; cost and artifact index moved to the supplement; orphan fill sentence retained without table.
- [3] qualified as US data; [21] URL checked; [9] blurring claim verified; mask source and Dataverse DOI added; HAM10000 collection 212 and DM-AHR commit hash cited.
- Declarations, availability, ethics, contributions, AI disclosure, cover letter, CLAIM checklist and changelog added.
- Gates: stale-phrase, cross-reference, abstract-count and verdict-consistency all PASS; all PDF content assertions PASS.
""")

append("reports/paper_qc_pages.md", """

## Final delivered PDF (15 pages)

- All 15 pages re-inspected. Abstract 189 words, one statement of each verdict; Fig. 5 has 95% CIs and one precision; Fig. 7 shows annotations beside detector masks; Fig. 6 has 20 hair-flagged images.
- Tables I-XVIII sequential; objective-to-outcome table is Table XI; cost/artifact index are in the 6-page supplement, not the main paper.
- `scripts/check_paper_gates.py`: G-PHRASE PASS, G-XREF PASS, G-ABSTRACT PASS, G-VERDICT PASS. `qc_pdf.py`: all content assertions PASS.
""")

append("reports/spend_log.md", """

## Measured totals

- E1+E2 timings from `reports/final_round/e1_e2_summary.json`: 5,787.21 GPU-s at $0.000694/s = $4.02.
- E4 timings from `reports/final_round/e4_summary.json`: 1,667.35 GPU-s at $0.000694/s = $1.16.
- New revision measured subtotal: $5.17, within the USD 8 cap. XAI overlay GPU seconds were not written to an artifact and are therefore NOT COSTED rather than guessed.
""")

print("reports updated")
