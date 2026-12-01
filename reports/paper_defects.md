# Resolved and unresolved defects — final paper revision

## Resolved

1. **Training-stop explanation.** Table X now states STOP because pre-registered gate (b) failed on our own 25k–55k lineage, with gates (c) and (d) not run. The −2.88 dB released-minus-50k comparison remains only as explicitly contextual evidence in Results V.E. Abstract, discussion and conclusion are consistent.
2. **Hypothesis verdicts.** H1 = mixed/benchmark-dependent; H2 = inconclusive and underpowered; H3 = inconclusive. Statements implying that hair removal was proven not to help were replaced with "absence of a significant improvement is not proof of no effect."
3. **DERMAHAIR comparison.** The three pixel-identical pairs were excluded from all three rows by ID; Cv2 was recomputed on the same 704 IDs (`cv2_dermahair_matched704.csv`: 25.34 dB, 0.7300). The table and abstract now use the matched result. The comparison is labelled exploratory.
4. **Eight-seed A* comparisons.** A−A* and Cv2−A* rows for full and hair-present subsets were added from `phase6_statistical_comparisons_v2_8seed.csv` (Appendix B, Table XII).
5. **Detector counts.** Recomputed from the frozen manifest: 402/7011 train, 111/1502 validation, 109/1502 test, 622/10015 overall. The unsynchronised 404/7011 value is explicitly superseded.
6. **Detector limitations.** The paper now explains that 0.570 sensitivity misses ~43% of labelled hair-positive images and states exactly what was re-selected: Cv2 generator training targets, hair-present evaluation subsets, and B/DullRazor preprocessing masks. Model weights, split and Arm A images were not re-selected.
7. **Grad-CAM language.** "At or below random chance" replaced by "near the random-patch baseline"; the random-patch baseline is distinguished from the fixed-centre Gaussian control; edge/corner findings no longer claim all such activations are harmless; Cv2's slightly-above-baseline value is noted.
8. **Conclusion.** Explicitly states H1 benchmark-dependent, H2 inconclusive/underpowered, H3 inconclusive.
9. **External real-hair findings.** Added as Appendix G with the 395-image proxy table, paired-bootstrap CIs and Holm p, the fine-tuning trade-off, and explicit disclosure of no paired natural hairless references, unverified lesion preservation, no blinded human ratings, and a separate detector configuration.
10. **Reproducibility methods.** Added actual ViT config (optimizer, LR, schedule, batch, augmentation, epochs, patience, seeds, eval geometry), diffusion config (128 px, 2,000 steps, Adam 1e-4, batch 4, dropout 0.2, clipping, sampling), image-quality construction (200 test images × 2 renderers, 400 pairs, renderer parameters, PSNR/SSIM/LPIPS settings), and explainability definitions (target layers, 14×14 reshape, rollout discard 0.9, recall/pointing, two baselines).
11. **References.** Six DOIs verified against publisher/index pages and added; Abbas et al. re-described as a comparative methodological study; dermatologist claim separated from ISIC challenge references; duplicated DullRazor statement removed; opening wording corrected; rhetorical phrasing removed.
12. **Supplementary reporting.** Creleased and defective C are explicitly labelled historical exploratory runs with reasons; A-score drift preserved; Appendix F defines area-normalised confidence drop and clarifies that 99.62% is the complement of the 0.38% mask; D36 paste-back gate failure disclosed; run-registry GPU-hours and price-based estimates added with unpriced entries clearly marked; confirmatory versus exploratory labels retained.
13. **Layout.** Back matter switched to one column; Table IX/X headers kept with data and marked as repeating headers; Figure 6 no longer clipped (20 distinct images verified); Figure 7 replaced with the labelled four-image/12-panel Mendeley sheet with a legend in the caption; Figure 8 enlarged; all table labels now Roman I–XIX; captions kept with figures; all in-text figure/table cross-references verified.

## Unresolved / disclosed limitations (not defects in the paper)

1. The external-validation `primary_inference_summary.json` reports 379 completed and 16 skipped of 395 requested, while `method_summary.csv` and `per_image_predictions.csv` contain 395 rows per method. The paper reports n = 395 from the latter files and the discrepancy is not reconciled in a source artifact.
2. The external validation final report section 10 says "500 images scored", while the method summary and primary inference configuration use 395. The paper uses 395 as requested and flags the experiment as separate/exploratory.
3. Eighteen of the 24 references were not re-verified against publisher metadata in this revision; no DOI was added for them and none was invented.
4. GPU entries whose recorded type is only "cuda" (3.58 h) and the A10 entry cannot be priced from the verified A100 rates; no invoice-level cost exists in the registry.
5. LPIPS is available in the artifacts for the released checkpoint and DullRazor paired sets, but not for the newly matched Cv2 recomputation; the paper does not claim an LPIPS value for that row.
6. Page 14 contains only the final paired-bootstrap table. It is not clipped, but the page is sparse; moving it would require shrinking Figure 8 and was not done to preserve legibility.
7. The paper's licence caveat (HAM10000 CC BY-NC 4.0; DM-AHR README versus LICENSE conflict) and the research-prototype statement remain, as required by project rules.

## Second-round fixes (new)

- Abstract missing "and" before the Cv2 value: fixed and verified in PDF text.
- "pre-registered" replaced by "pre-specified (committed before the run)" at all 10 occurrences in the generator (0 remaining in PDF).
- VI.C fragment "The released iteration-curve evidence.": replaced by an explicit statement that the released-checkpoint comparison is contextual only.
- Grad-CAM border: pre-specified per-image diagnosis ran on validation only. The cause criterion was not met (5/12 edge-dominated, 0/12 token outliers, 4/12 artefact-token support, 7/12 lower ratio for the alternative layer), so primary Grad-CAM is called uninterpretable and excluded from H3 in abstract, XAI results and discussion.
- Table IX: random-patch baseline stated as geometry-matched under model_frame_v2 with per-arm values read from the artifact.
- Figures 6 and 7 are now cited in Methods III.E and III.C; Fig. 6 was rebuilt from 20 hair-flagged validation images sampled with seed 20261130 from 111 hair-present rows.
- Table XV duplicate row removed; priced total explicitly a lower bound ($9.16; 3.59 unpriced GPU-hours).
- Table XIX Holm p shown as <0.0004 (bootstrap floor 2/5001).
- Overlap between synthetic-pair photographs and hair-present test images stated: 16 of 109 hair-present test images (also 8.00% of the 200 synthetic photographs).
- [9] full text checked: DullRazor blurring claim supported. The dermatologist-level sentence now cites [6] only for that claim, with [7]/[8] limited to ISIC challenges; [21] ISIC Archive checked live and cited in text.
- Added `scripts/check_paper_gates.py` with stale-phrase and cross-reference gates; both PASS.

### Still unresolved (disclosed)

- External-validation n discrepancy (379 done / 16 skipped in the primary log versus 395 rows per method; report text says 500) remains; the paper reports n=395 from the summary files.
- 18 of 24 references still not re-verified against publisher metadata; no DOI invented.
- Page 14 remains sparse (final table only); retained for figure legibility.

## Third-round fixes (final)

- Long-form term defined once in III.G; short form used elsewhere. New G-TERM gate verifies exactly one long-form occurrence.
- H3 now stated as not testable here in abstract, XAI results, VI.A and conclusion; off-centre rollout versus shifted-Gaussian control reported as a descriptive observation (0.113-0.124 recall points from the artifact).
- Border analysis labelled a 12-image pilot in Methods III and Results V.D; the small recall change (-0.015) is explicitly flagged as unresolved.
- Fig. 5 caption now gives bf16 archived lineage points and fp32 re-scored points.
- Appendix A pointer corrected to the actual lesion-masking table (Table XVI after deletion of the paste-back table), with sample count and seed count read from the artifact.
- Table XVI (paste-back settings) deleted because no PSNR/SSIM artifact exists for those 120 validation images; D36 sentence and an artifact-derived sentence retained.
- [3] qualified as US data; [21] canonical URL checked; [9] DullRazor-blur claim verified against the full text.
- Gates: G-PHRASE PASS, G-TERM PASS, G-XREF PASS; PDF 14 pages, 18 tables (I-XVIII), 8 figures, 24 references.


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


## Final reviewer-pass fixes

- Detector order corrected; 7.3% wording corrected; Table X/Fig.5/VI.C/V.F reconciled; classification power corrected; DERMAHAIR intervals and hair-added breakdown added; v1/v2 reuse clarified.
- Real GitHub URL, funding/authorship placeholders and assumed ethics exemption removed from the manuscript; anonymized availability and pending ethics determination stated; declarations retained in a client-facing file.
- Missing spaces and display typos fixed; dense three-seed comparison table moved to supplement S13; confusion matrices added to supplement S12; objective table kept with heading on a fresh page.


## Final full-read corrections

- Synthetic references renamed to pre-corruption references with explicit scope; 70k heterogeneity stated in V.F, VI.C and Fig. 5; abstract 7.3% sign, duplicate 41.04 sentence and four-arm macro-F1 list corrected; [24]/[25] citations swapped to bibliography order; renderer range fixed to 8-19.
- Restored the missing 224 px input value, closed the parenthesis in the eight-seed hair-present sentence, repaired two narrow tables, removed a spurious repeated table header, removed a near-empty page, and relabelled Fig. 8 with published arm names.
- Five verification passes over the rebuilt 15-page PDF: full text read, artifact-to-PDF numeric audit, page-by-page visual inspection, automated gates/QC, and a final end-to-end read. All four gates and all PDF content assertions pass.
