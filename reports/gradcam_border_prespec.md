# Pre-specification: cause of border-dominated primary Grad-CAM maps

Committed before running any new inference job. Validation-only; no test image, label, mask or
metric is used. No model is trained or changed. This is diagnostic evidence for the paper's H3
wording only.

## Data and model
- 12 validation images: `splits.csv`, `split == "val"`, first 12 rows in file order (the same
  images used by the existing border diagnosis artifact).
- Arm A, seed 42 checkpoint (existing frozen checkpoint, SHA-256 recorded in the job output).
- Model frame: 224 px, `model_frame_v2`; top saliency fraction 0.2 from `configs/sampling.json`.
- Lesion masks: `mask_manifest_x1.csv`, `status == "ok"`, carried into the model frame with
  nearest-neighbour resampling by the shared `mask_to_model_frame` helper.

## Pre-specified measurements (per image)
1. **Edge share**: fraction of the top-20% saliency pixels lying in the outer 24-px ring of the
   224×224 map (equivalently the outer token row/column of the 14×14 grid). An image is
   *edge-dominated* when edge share > 0.50.
2. **Token-norm outlier**: using tokens after `ln_1` of the last encoder block (class token
   dropped, reshaped 14×14), the image is an outlier when the maximum outer-token L2 norm
   exceeds (interior mean + 3 × interior SD).
3. **Artefact-token test**: zero the outer-ring token activations at the last `ln_1` in a
   forward hook, recompute primary Grad-CAM, and record the change in lesion recall (top-20%
   overlap with the lesion mask) and the change in edge share. The test *supports an artefact
   explanation* for an image when |Δrecall| ≤ 0.05 and edge share falls by ≥ 0.10.
4. **Alternative layer**: per-image edge/centre saliency ratio for `last_ln1` (primary) and
   `patch_grid` (sensitivity). The alternative layer is counted less edge-dominated when its
   ratio is lower than the primary ratio.

## Decision rule (fixed before the run)
- If at least 6 of 12 images are edge-dominated **and** at least 6 are token-norm outliers
  **and** at least 6 satisfy the artefact-token criterion, report this as a located cause
  (border tokens produce a map-localisation artefact that does not track lesion evidence).
- Otherwise report that no cause was established. In that case, and in either case if the
  primary map remains near the baseline, state that primary Grad-CAM is uninterpretable for
  lesion localisation and exclude it from the H3 argument; H3 then rests on attention rollout
  and the sensitivity map, with the same seed-spread rule.

## Output
- `reports/final_round/gradcam_cause_per_image.csv` and `gradcam_cause_summary.json` on the
  Modal volume, downloaded to the repository, with checkpoint hash and image IDs.
- All thresholds above are fixed here; no test result is used to choose them.
