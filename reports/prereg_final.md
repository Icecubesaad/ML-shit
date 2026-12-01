# Pre-registration — final submission-ready revision

Committed before any new experiment in this round. No model is trained or fine-tuned. All tuning
uses validation or the designated tuning half only. Test data are scored once per frozen
checkpoint; E4 is explicitly exploratory and pre-registered here before any test image is touched.

## Scope and rules

- Total new GPU spend cap: USD 8.00. A small benchmark must measure seconds/unit before any
  job estimated above USD 2. Log wall-clock, GPU type and price basis for every job.
- Prices previously read from the provider page: A100-80GB $0.000694/s; A100-40GB $0.000583/s.
  If a price cannot be verified, record GPU-hours only.
- Every reported number is generated from a CSV/JSON artifact. No hand-edited experimental value.
- Hypotheses are verdicts by rule, not targets. H1 is mixed/benchmark-dependent; H2 is
  inconclusive/underpowered unless a Holm-adjusted p < 0.05 appears; H3 is not testable here
  unless a pre-specified, geometry-matched endpoint survives the seed-spread rule.
- Arms in this pre-registration use working labels: Orig (A), Orig-128 (A*), DullRazor (B),
  DM-AHR-rebuilt (Cv2), DM-AHR-released (Creleased). The manuscript will use the descriptive
  names; internal ids remain only in artifacts.

## E1 — Authors' low-resolution condition on DERMAHAIR

- Inputs: the same 704 DERMAHAIR pairs used by the released-checkpoint reproduction, excluding
  the three pixel-identical pairs by ID.
- Conditions: (i) authors' condition: hairy image -> 16x16 bicubic -> upsample to 128 px;
  (ii) our adapter's 128 px condition. Both at 2,000 steps, plus 50- and 10-step respaced runs.
- Endpoints: mean PSNR, SSIM and LPIPS against the clean reference; per-pair CSV.
- Decision rule: if the authors'-condition 2,000-step PSNR is within 2 dB of 41.04 dB, report
  "reproduced under the authors' condition". If it is below the 35.24 dB already measured for
  the 128 px condition, report that the published protocol cannot be the 16 px pipeline.
  Otherwise report the gap without a reproduction claim.

## E2 — Fair DERMAHAIR comparison

- Split the 704 pair names by `sha256(name)[:8] mod 2`: parity 0 = tuning half, parity 1 =
  held-out half. Record the split CSV and per-class counts.
- Tuning half only: choose DM-AHR-rebuilt start `t0` from {600, 1000, 1500, 1999} by highest mean
  PSNR; choose the DullRazor kernel length and black-hat/top-hat thresholds from a fixed grid
  at the image scale actually used, by highest mean PSNR. Record every trial.
- Held-out half: report released checkpoint, tuned DM-AHR-rebuilt and tuned DullRazor with
  pair-level bootstrap CIs (lesion/cluster not applicable here; resample pairs 10,000 times).
- State the resolution at which each method runs. No held-out value influences a choice.
- Interpretation: descriptive comparison only; do not change the confirmatory H1 verdict from
  the project synthetic pairs unless the pre-specified rule above fires in E1.

## E3 — Certify gate (b)

- Re-score the archived 25k, 50k and 55k snapshots in fp32 on the same validation pairs and
  seeds as the existing decision task, with paired bootstrap CIs over lesion groups.
- Compute gain per doubling with a CI. Apply gates (b)-(d) exactly as written in
  `reports/iteration_rule.md`; gate (a) is not re-opened.
- If GO: report "GO, not executed" and a measured cost estimate to 100k/200k. If STOP: report
  the certified reason. Redraw Fig. 5 with error bars, one precision, three lineage snapshots,
  and no implied trend line to the released checkpoint.

## E4 — Hair-added classification test (exploratory)

- Add the frozen standard and hard synthetic-hair renderers to all 1,502 test images (two
  rendered variants per image). No retraining.
- For each variant produce three inputs: hairy, DullRazor-cleaned and DM-AHR-rebuilt-cleaned.
  State that the geometry differs between these inputs (Orig keeps 600x450; cleaned arms store
  128x128 for hair-present images).
- Score with the existing eight frozen Orig checkpoints only. Primary endpoint: macro-F1 with
  the two-level lesion-group + seed bootstrap. Secondary: per-seed paired differences.
- Pre-specified interpretation: any difference is exploratory and mirrors the DM-AHR paper's
  synthetic-hair claim; it cannot override the confirmatory H2 endpoint.

## E5 — Detector operating point

- From the existing 395-image labelled set, use the tuning half to sweep thresholds; report
  sensitivity, specificity and Dice across the grid, mark the chosen point and state the grid
  objective from `reports/real_hair_validation/detector_retune.json`.
- Report old and retuned sensitivity AND specificity on the held-out half; the old sensitivity
  is expected near 0.998 (verify from artifacts, do not assume).
- Discuss pass-through contamination: about 43% of labelled hair-positive images are unflagged.

## Analysis and tables (M2)

- Every comparison table gets family and raw-p columns. One labelling rule: Orig-DullRazor and
  Orig-Orig-128 are "pre-specified in v2"; every DM-AHR-rebuilt and DM-AHR-released row is
  "exploratory". Apply to all tables including the arm table.
- Image-quality bootstrap clusters by clean photograph/lesion group, not by rendered pair.
- State selection of the 200 synthetic-pair photographs and the 200 lesion-masking test images;
  quantify clean-reference contamination by the detector.
- Add a power paragraph from the measured 7.3% hair-present rate: minimum detectable difference
  for the full test and the 109-image subset.
- Add paired differences with CIs to the lesion-masking table; reword "largest drop" to what the
  CIs support. Add an off-centre table (rollout, patch grid, per arm, CIs) and cite its numbers
  in the abstract. Replace the seed-42 per-class table with eight-seed means and SDs.

## Explainability and figures (M3)

- Add an overlay figure: six random and six failure test images, original / rollout / patch-grid
  Grad-CAM / lesion mask per arm.
- Report rollout discard ratio 0.0 as well as 0.9.
- Verify whether Fig. 7 masks are detector output or dataset annotations from the generating
  code; fix the caption and, if they are detector output, show annotations alongside.
- Remove "left strands largely intact" unless a table row supports it.

## Text and structure (M4-M5)

- Fix III.C sensitivity wording; state exactly what the retune changed.
- Delete process-leak sentences and internal IDs from the manuscript.
- Verify Adam vs AdamW from code; state LR at stopping and median stopping epoch; round floats.
- Add proposal alignment, objective-to-outcome table, expanded threats, and the missing citations.
- Abstract at most 250 words with one statement of each verdict.
- Descriptive arm names; no file paths in captions; move cost and artifact-index appendices to a
  supplement; delete the orphan mask-restricted fill.

## Deliverables (M6)

Manuscript DOCX/PDF, supplement PDF, cover letter, CLAIM checklist, one-page changelog, spend log,
and a list of items needing the client's decision (venue, authorship, licensing).

## Final gates (M7)

1. Every number traces to a CSV via a generator.
2. Stale-phrase check: none of the forbidden phrases listed in the brief.
3. Cross-reference check passes.
4. Abstract word count <=250 and verdicts match Discussion.
5. Split hash unchanged; test not re-tuned; spend within cap.
6. Spell/grammar pass; PDF renders; checked DOIs resolve.
