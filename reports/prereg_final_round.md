# Pre-registration: final round (committed BEFORE any new test run)

Status: written and committed before any new test-set scoring. All design choices below are made on validation data only. The test split is scored once per final frozen checkpoint. No improvement is claimed unless the measured data support it.

## Alignment with the proposal

The attached MDPI proposal states the objective: an Explainable Vision Transformer for skin lesion classification from dermoscopy images, integrating (1) DM-AHR diffusion hair removal that preserves lesion morphology and texture, (2) ViT classification of seven HAM10000 categories, and (3) Grad-CAM and attention maps verifying that the model attends to clinically meaningful lesion regions. The paper will report these three components as a controlled comparison with documented failure modes. Expected results in the proposal are treated as hypotheses, not outcomes.

## Endpoints (fixed)

1. Classification: test macro-F1 (primary), weighted F1, balanced accuracy, per-class precision/recall/F1/AUC/specificity, full test and hair-present subset.
2. Image fidelity: PSNR, SSIM at 128 px and native resolution, LPIPS, on held-out synthetic pairs and real-strand tests.
3. Explainability: lesion-overlap recall and pointing at top 20%, seed-averaged Grad-CAM at the last encoder block and attention rollout, insertion and deletion curves (AUC), lesion-masking test (accuracy drop), off-centre shift up to 30%.
4. Statistics: lesion-grouped two-level bootstrap (10,000 replicates), Holm within declared families, p floored at 2/(replicates+1).

## Subsets and data boundary

- Parameter and threshold choices: validation sources only. The retuned detector (SHA-256 9b2226e2…) is already frozen from independent data.
- Test scoring: one pass per final frozen checkpoint after all parameters are fixed. No test metric influences a choice.
- Hair-added test: synthetic hair rendered on test images from the frozen test split, two fixed renderers, same seeds as the v2 H1 run.
- Hair-augmentation baseline: ViT trained on train images with synthetic hair added (train split only), evaluated once on the same frozen test split.

## Work items and stop rules

- W2. Mask-restricted full-resolution fill (Cv2p2): existing 128 px diffusion fill pasted back only where the retuned detector mask fires. Grid tau in {8,16,24,32}, dilate in {0,1}, refine fixed on. Choose by validation PSNR; freeze before test. Stop if validation PSNR is not above the unmodified input or if lesion pixels change materially.
- W3. Hair-added test and hair-augmentation baseline: compare original, DullRazor, diffusion and augmentation baseline. Report as measured; no claim of improvement unless CI excludes zero and Holm p < 0.05.
- W4. Power: lesion-grouped cross-validation would require retraining the diffusion model per fold or non-HAM training data. Estimated below. Not run in this round because the estimate exceeds the cheap cap; recorded as NOT VERIFIED with the reason.
- W5. Explainability additions on the final checkpoints: seed-averaged maps, insertion/deletion curves, lesion-masking test, mean maps and success/failure overlays. Computed on validation first; test scored once.

## Stop rules

1. If a validation gate fails, drop that arm and report the failure; do not tune on test.
2. If a test result shows no difference, report a null result. If it shows a disadvantage, report that.
3. No checkpoint is re-scored on test after seeing its test result.

## Cost estimate (prices: A100-80GB 0.000694 USD/s, from reports/compute_plan.md)

| Item | Basis | Est. seconds | Est. USD |
|---|---|---:|---:|
| W2 pasteback (CPU) and validation grid | numpy/opencv over ~10k images | 600 | 0.00 |
| W3 three ViT trainings (augmentation baseline) | measured ~350 s each | 1050 | 0.73 |
| W3 three evaluations | measured ~20 s each | 60 | 0.04 |
| W5 insertion/deletion + maps (3 seeds, 300 images) | forward passes + Grad-CAM | 900 | 0.62 |
| Figures and tables | CPU | 0 | 0.00 |
| Total | | ~2610 | **~1.39 USD** |

Soft cap for this round: 5.00 USD. If an estimate exceeds it, stop and ask.
