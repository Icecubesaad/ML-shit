# Final numerical reconciliation — publication-readiness revision

Scope: all values below were recomputed from files that already existed before this revision.
No model was trained, fine-tuned, or re-scored on a new test checkpoint. The generator
`scripts/94_build_full_paper.py` reads the reconciliation artifact at build time; it does not
contain hand-entered experimental numbers except where a value is explicitly documented as
historical context.

Machine-readable source: `artifacts/logs/final_reconciliation.json` (built by
`experiments/final_round/reconcile_final.py`).

## 1. Detector counts — frozen v2 manifest

Source: `reports/final_round/hair_screening_v2.csv`, retrieved from Modal volume
`dmahr-vit-vol`, 10,015 rows, columns `image_id, split, dx, group_id, hair_coverage,
hair_present, detector_config_sha256`.

| Split | hair-present | Images | Rate |
|---|---:|---:|---:|
| Train | 402 | 7,011 | 5.7338% |
| Validation | 111 | 1,502 | 7.3901% |
| Test | 109 | 1,502 | 7.2570% |
| All | 622 | 10,015 | 6.2107% |

The earlier "404 / 7,011 (5.76%)" train figure was from an unsynchronised summary and is
superseded. The 6.2% versus 7.7% discrepancy in older screening notes is a detector threshold
difference (1% coverage in the frozen configuration, 12% after retuning), not a change in
ground-truth hair prevalence. The paper reports the manifest-derived values.

Detected image-level performance on 395 independent labelled images: sensitivity 0.570
(98/172, Wilson 95% CI 0.495–0.641), specificity 0.923 (24/26, Wilson 95% CI 0.759–0.979),
pixel Dice 0.420. Old detector: specificity 0.038 (Wilson 0.011–0.130), pixel Dice 0.302.
Source: `artifacts/logs/paper_numbers.json`.

## 2. DERMAHAIR pair matching

Sources: `artifacts/logs/dermahair_repro_pairs.csv` (707 rows per setting),
`reports/final_round/cv2_dermahair_704.csv` (707 rows),
`reports/final_round/dermahair_retuned_dullrazor_704.json` (704 valid),
`artifacts/logs/dermahair_repro.json` (`n_pairs_excluded_identical = 3`).

Three pairs have pixel-identical hairy and clean references (undefined PSNR) and are excluded
from every released-checkpoint mean: `dfskin_69.jpg`, `melskin_8.jpg`, `vascskin_44.jpg`.
Cv2 was recomputed on the same 704 IDs and saved to
`reports/final_round/cv2_dermahair_matched704.csv`. All rows use the "up" geometry PSNR/SSIM.

| Method | IDs | PSNR (dB) | SSIM |
|---|---:|---:|---:|
| Released checkpoint, 2,000 steps | 704 | 35.2395 | 0.91748 |
| Cv2, matched recomputation | 704 | 25.3418 | 0.73001 |
| Retuned DullRazor | 704 | 25.2935 | 0.76911 |

Cv2 minus released = −9.8977 dB. The abstract's previous 25.36 dB (707 unfiltered IDs) was
replaced by the matched 25.34 dB. This comparison is labelled exploratory and non-confirmatory.

## 3. Eight-seed geometry controls

Source: `reports/real_hair_validation/v2/phase6_statistical_comparisons_v2_8seed.csv`.

| Subset | Comparison | Difference | 95% CI | p raw | Holm p |
|---|---|---:|---|---:|---:|
| full | A − A* | +0.006 | [−0.027, +0.038] | 0.724 | 0.724 |
| full | Cv2 − A* | −0.016 | [−0.043, +0.010] | 0.238 | 0.476 |
| hair_present | A − A* | +0.054 | [−0.036, +0.134] | 0.230 | 0.255 |
| hair_present | Cv2 − A* | −0.073 | [−0.170, +0.019] | 0.127 | 0.255 |

No Holm-adjusted p is below 0.05. These rows are in Appendix B of the paper.

## 4. A-score drift

Recomputed from the same comparison CSVs (three-seed and eight-seed): v2 three seeds 0.750846;
v2 eight seeds 0.744017; v1 eight seeds 0.741 ± 0.024 (`reports/PROGRESS.md`, decision D38).
The difference between the two eight-seed estimates is within the reported seed SD and is
described as seed-set drift, not a result.

## 5. External real-hair proxy study (separate experiment)

Sources: `reports/real_hair_validation/method_summary.csv`,
`reports/real_hair_validation/base_vs_finetuned_comparison.csv`,
`reports/real_hair_validation/primary_inference_summary.json`,
`reports/real_hair_validation/final_real_hair_validation_report.md`.

| Method | n | Hair changed | Non-hair changed | Residual proxy |
|---|---:|---:|---:|---:|
| Base DM-AHR | 395 | 0.377 | 0.064 | 0.342 |
| Fine-tuned DM-AHR | 395 | 0.394 | 0.080 | 0.315 |
| DullRazor | 395 | 0.585 | 0.159 | 0.186 |

Paired image-level bootstrap (5,000 replicates, seed 20261117), fine-tuned minus base:
hair-region change +0.0173 [0.0121, 0.0223], Holm p = 0.000; non-hair change +0.0158
[0.0115, 0.0198], Holm p = 0.000; residual hair proxy −0.0272 [−0.0363, −0.0182],
Holm p = 0.000. Reported in Appendix G as proxies only.

## 6. Compute from the run registry

Source: `artifacts/logs/run_registry.jsonl` (127 entries). Seconds were summed by recorded GPU
label; no cost value exists in the registry itself.

| GPU label | Seconds | GPU-hours | Estimated cost |
|---|---:|---:|---:|
| A100-80GB (both label spellings) | 7,855.37 | 2.18 | $5.45 at $0.000694/s |
| A100-40GB (both label spellings) | 6,354.58 | 1.77 | $3.70 at $0.000583/s |
| A10 | 7.78 | 0.002 | not priced |
| cuda (hardware type absent) | 12,902.08 | 3.58 | not priced |

Priced total: $9.16. These are estimates from published unit prices, not invoice totals.

## 7. PDF assertion checks

Checked on the rendered `artifacts/reports/Full_Research_Paper.pdf` (14 pages) with
`experiments/final_round/qc_pdf.py`; results in `artifacts/logs/paper_qc_report.json`.

| Assertion | Result |
|---|---|
| Table stop reason is gate (b), not the −2.88 dB contextual comparison | pass |
| No "STOP because a ~725k checkpoint was 2.88 dB worse" | pass |
| H1 mixed / benchmark-dependent; H2 inconclusive and underpowered; H3 inconclusive | pass |
| "at or below random chance" removed; random-patch baseline distinguished from Gaussian | pass |
| 704 matched-ID DERMAHAIR comparison present | pass |
| Detector count 402/7011 present | pass |
| Appendix G present with separate detector and limitations | pass |
| Paste-back validation-gate failure disclosed | pass |
| GPU-hours and estimated costs present | pass |
| Abbas et al. described as comparative methodological study | pass |
| No "A clinical evaluation of DullRazor" claim | pass |


## 8. Second-round fixes (all recomputed before the paper rebuild)

- **Synthetic/test overlap** (
eports/final_round/synthetic_pairs_v2.csv and frozen manifest):
  400 pairs from 200 test photographs; 16 of those 200 are among the 109 hair-present test
  images (8.00% of synthetic photographs, 14.68% of hair-present test images).
- **Random-patch baseline**: per-image 
and_patch_recall in
  rtifacts/logs/xai_v2/xai_A_seed42_test.csv carries rame = model_frame_v2; the arm
  summaries give 0.192692 (A/B) and 0.191916 (A*/Cv2). Table IX now states this is
  geometry-matched to the v2 arm scores.
- **Grad-CAM border cause** (pre-specified in 
eports/gradcam_border_prespec.md): 12
  validation images, arm A/seed 42. Edge-dominated primary maps 5/12; token-norm outliers
  0/12; artefact-token criterion 4/12; alternative patch-grid less edge-dominated 7/12.
  Mean edge share fell from 0.442 to 0.055 when outer tokens were zeroed, with mean lesion
  recall change -0.015. The >=6/12 cause criterion was not met, so no cause was established;
  primary Grad-CAM is excluded from H3. Source:
  
eports/final_round/gradcam_cause_summary.json.
- **Figure 6 rebuild**: 20 validation images flagged hair-present, sampled with seed 20261130
  from 111 hair-present validation rows (
eports/final_round/fig6_selection.csv).
- **Table XV**: duplicate row removed. Priced rows sum to $9.16; 3.59 GPU-hours (cuda/A10)
  are unpriced, so the total is a lower bound.
- **Table XIX**: Holm p displayed as <0.0004, computed from the bootstrap floor 2/(5000+1).
- **Citations**: Abbas et al. full text downloaded from the author page; its DullRazor
  blurring claim is explicit. Reference [21] ISIC Archive URL verified live on 1 Dec 2026.

## 9. Third-round consistency fixes (final)

- **Terminology**: `pre-specified (committed before the run)` is defined exactly once in
  Methods III.G; all other occurrences use `pre-specified`. Enforced by new gate G-TERM.
- **Off-centre rollout versus shifted Gaussian** (`phase6_xai_summary_v2.csv`, frame
  `off_centre`, method `rollout`, metric `recall`): recall minus `baseline_gauss` is
  A +0.1133, B +0.1241, A* +0.1192, Cv2 +0.1199. Reported as 0.113-0.124 recall points,
  descriptive only, in the abstract and Discussion VI.A.
- **Border pilot**: the 12-image arm-A/seed-42 diagnosis is labelled a pilot in Methods III
  and Results V.D; zeroing edge saliency changed mean lesion recall by -0.0154, so the cause
  is explicitly unresolved.
- **Fig. 5 caption**: archived 25k/50k/55k points are bf16; the 50k, 70k and released points
  are fp32 re-scorings (source: `experiments/iteration_decision/analyze_iteration.py` and
  `reports/iteration_decision.md`).
- **Table XVI**: no PSNR/SSIM artifact exists for the mask-restricted fill on the 120
  validation images (`w2_val_grid.csv` has coverage/lesion-change columns only), so the table
  was deleted and the D36 sentence plus an artifact-derived sentence retained. The
  lesion-masking table is therefore Table XVI; Appendix A now points to Table XVI.
- **Reference [3]** is US incidence data and is qualified as such in the introduction.
  Reference [21] resolves to the canonical `https://www.isic-archive.com/` (both www and
  non-www forms redirect there); no URL change was needed.


## 10. Final submission-ready experiments

- E1: authors' 16 px-to-128 px condition at 2,000 steps gave PSNR 23.4997 dB, SSIM 0.6946 and LPIPS 0.5746 on 704 pairs, versus 35.2399 dB for the 128 px condition. Pre-stated rule selected "published protocol cannot be the 16 px pipeline" (below 35.24 dB, not within 2 dB of 41.04).
- E2: hash split 360 tuning / 344 held-out pairs. Chosen Cv2 t0=1000; chosen DullRazor kernel 11, thresholds 24/24 at 128 px. Held-out PSNR: released 35.5238 [35.0978, 35.9539], DM-AHR-rebuilt 26.0457 [25.3812, 26.6934], DullRazor 25.8161 [25.2000, 26.4557] dB. The latter two intervals overlap.
- E3: certified from existing fp32 per-pair outputs; 25k/55k checkpoints absent (documented deviation). Gate (b) FAIL: 50k-to-70k gain 0.4794 [0.1832, 0.7704] dB, below the 0.5 dB bar; verdict STOP, not executed.
- E4: exploratory hair-added classification on all 1,502 test images, eight Orig checkpoints. Standard renderer: hairy 0.7136, DullRazor 0.7138, DM-AHR-rebuilt 0.6910. Hard renderer: hairy 0.6093, DullRazor 0.7047, DM-AHR-rebuilt 0.6648. Two-level bootstrap CIs and per-seed paired differences in `reports/final_round/e4_bootstrap.csv` and `e4_paired_differences.csv`. Confirmatory H2 unchanged.
- E5: 197-image tuning sweep over coverage thresholds {0.01, 0.04, 0.08, 0.12, 0.20}; chosen 0.12. Held-out old detector sensitivity 1.000 / specificity 0.038; retuned sensitivity 0.570 / specificity 0.923. Fig. 7 masks confirmed as dataset annotations, not detector output.
- Spend: E1+E2 measured 5,787.21 GPU-s; E4 measured 1,667.35 GPU-s; at $0.000694/s this is $5.17, within the $8 cap. XAI overlay GPU seconds were not recorded in an artifact and are not costed.


## 11. Final reconciliation after reviewer pass

- Abstract detector statistics now follow the held-out artifact: old specificity 0.038 / sensitivity 1.000; retuned specificity 0.923 / sensitivity 0.570.
- Abstract and Methods V.C state 109/1502 (7.3%) as detector-flagged hair-present prevalence, not as the fraction of images differing between every arm; Orig-128 changes geometry for the whole test split.
- Table X, V.F, VI.C and Fig. 5 agree: 25k/55k checkpoints absent; only certified within-lineage gain is 50k-to-70k = 0.479 [0.183, 0.770] dB at 1.4x, below the 0.5 dB bar but not a doubling; STOP is procedural.
- Classification power now uses `phase6_statistical_comparisons_v2_8seed.csv`: MDD 0.054 macro-F1 full test, 0.165 hair-present; the 0.01 dB image-quality statement was removed.
- DERMAHAIR tuning table added with n=344 held-out pairs and pair-level bootstrap CIs; E1 wording softened to “not reproduced under the tested 16 px condition”.
- Hair-added classification table added with macro-F1, 95% CI and seed range for all six renderer/input cells.
- v2 comparisons explicitly labelled post-v1 reanalysis of the same frozen test cohort; family labels shortened to “Pre-spec. v2 reanalysis”.


## 12. Final pass corrections (no computation change)

- The 400 synthetic pairs use the unmodified source photograph as a **pre-corruption reference**, not a verified hairless reference: 16 of 200 source photographs were already detector-flagged hair-present, and the retuned detector misses about 43% of labelled hair-positive images. The endpoint measures reconstruction after artificial hair is added, not fidelity to genuinely hairless skin. The same terminology is used in III.F and the threats-to-validity section.
- The 70k checkpoint is the 50k base plus 20k iterations on real-strand composites; V.F, VI.C and Fig. 5 now state that the training phase and data distribution change, so 50k-to-70k is not a homogeneous training-iteration comparison.
- Abstract: 109/1502 (7.3%) retains the percent sign; the duplicate 41.04 dB non-reproduction sentence was removed; all four macro-F1 arms are labelled, including the 128 px control (0.740 at three seeds, 0.738 at eight). Values are read from phase6_statistical_comparisons_v2.csv and its eight-seed counterpart.
- Citations corrected to bibliography order: human-computer collaboration [25], HAM10000 segmentations [24].
- Standard renderer curve count is 8-19 in both III.E and Fig. 2, matching `rng.integers(8, 20)` in `src/dm_ahr_vit/data/synthetic_hair.py`.
- Additional defects found in the full-text read and fixed: missing 224 px input value in III.B, unclosed parenthesis in the eight-seed hair-present comparison, malformed DERMAHAIR and lesion-recall table layout, and internal arm IDs in the Fig. 8 image.
