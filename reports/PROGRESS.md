# Progress ledger

Updated after every phase. A fresh session should be able to resume from this
file alone.

## Status

| Phase | Gate | Status | Evidence |
|---|---|---|---|
| 0 Environment | G1 | PASS | `artifacts/logs/environment_report.json` (A100-80GB, torch 2.5.1+cu124) |
| 1 Data audit | G2 | PASS | 11,720 collection images, 10,015 C0, 1,705 quarantined, class counts match expected exactly |
| 2 Splits | G3 | PASS | 7,011/1,502/1,502, zero group/lesion/hash overlap, hash frozen |
| 3 Hair screening + Arm B | G6 | PASS | 8,993 hair-present, 10,015 B and A* outputs written |
| 4 DM-AHR smoke | G5 | PASS | batch 16 returns 16 images, geometry preserved, reload identical |
| 5 Diffusion training | G4 | PASS | 20,000 iters, train split only, val split only for selection |
| 6 Arm C sampling | - | PASS | 8,993/8,993 hair-present images at 1,000 steps (labelled ablation) |
| 7 ViT training | G7 | PASS | 12 of 12 runs (A, B, A*, C x 3 seeds) |
| 8 Classification eval | G8 | PASS | 12 of 12 checkpoints evaluated on the locked test split |
| 9 Image quality | G9 | PASS | 186 held-out pairs, all three conditions scored |
| 10 Explainability | G10 | PASS | 9 runs x 1,502 test images, X1 tier |
| 11 Statistics | G11 | PASS | 10 comparisons, Holm-corrected, 10,000 replicates |
| 12 Report + handover | G12-G14 | PASS | report, inventory, acceptance 14 PASS / 0 FAIL / 0 BLOCKED |

## Final acceptance state

`artifacts/logs/acceptance_report.json`: **14 PASS, 0 FAIL, 0 BLOCKED**.

**G13 closed.** Arm A, seed 42 was re-run from scratch into a fresh directory
through the same entrypoint. Recorded and reproduced validation macro-F1 are
identical to 16 significant figures (0.7783361, absolute difference 0.0 against
a 0.02 tolerance). The log is `artifacts/logs/reproduction_log.json`.

One functional item remains open, and it is a scope blocker rather than a defect:
**F04 (DERMAHAIR provenance)**. No Kaggle credentials were configured, so the
kit's required synthetic-hair fallback was used. It is recorded as blocked with
evidence; the DERMAHAIR route was never silently substituted.

## Arm C is a labelled ablation, not the paper's method

Arm C ran at **1,000 sampling steps instead of the reference 2,000**, with bf16
autocast, because the account balance could not cover the full-step run. This is
recorded in decision log D12, in `configs/dmahr.json`, in every per-image CSV
(`num_timesteps` column) and in the report. The A-C and B-C comparisons answer
"does a half-budget DM-AHR help?", not "does DM-AHR help?".

## Headline results (real, from artifacts)

Test macro-F1, mean ± SD over 3 seeds, 1,502 test images:

| Arm | macro-F1 | accuracy | macro AUC |
|---|---|---|---|
| A original | 0.750 ± 0.005 | 0.858 | 0.969 |
| A* 128 px | 0.732 ± 0.008 | 0.851 | 0.969 |
| B DullRazor | 0.698 ± 0.009 | 0.842 | 0.965 |
| C DM-AHR (1,000-step ablation) | 0.426 | — | — |

- **A vs B**: +0.052 macro-F1, 95% CI [0.019, 0.087], p_holm = 0.0012.
  Do not read this as evidence that hair removal hurts: our DullRazor settings
  damage lesions on real hair (decision log D31), so the gap is confounded.
- **A vs A***: +0.018, CI [-0.008, 0.045], p_holm = 0.167. The 128 px
  resolution change alone is not a significant effect.
- **A vs C**: +0.324, CI [0.283, 0.366], p_holm < 0.0001. Arm C is far worse
  because its images come from a defective training run (inverted noise-level
  signal), not because DM-AHR cannot help.
- **B vs C**: +0.272, CI [0.225, 0.320], p_holm < 0.0001.
- **Image quality** (186 held-out pairs): B improves PSNR 22.13 -> 35.73 and
  SSIM 0.520 -> 0.918 versus the hairy input. Arm C scores 16.31 / 0.130,
  *worse than doing nothing*, because the 20,000-iteration checkpoint was trained
  with an inverted noise-level signal (diagnosis of "undertrained" retracted;
  see `reports/oneshot_diagnostic_report.md`).
- **Explainability** (X1, 1,502 images): Grad-CAM lesion-overlap@20% 0.38,
  attention rollout 0.55-0.60, against a uniform chance baseline of 0.20 and a
  centred-Gaussian baseline of 0.64. Rollout does not beat the Gaussian
  baseline, so its apparent alignment is largely a centre bias.

## Measured compute

See `reports/compute_plan.md`. Headline measured units:

- DM-AHR sampling: 4.35 s/image at batch 32 on A100-80GB.
- DM-AHR training: 20,000 iterations in 706 s.
- ViT-B/16: ~17 s/epoch, full early-stopped run ~420 s.

## Failed attempts and fixes (do not repeat)

1. **Serial file I/O over the Modal Volume.** Reading 11,720 images one at a
   time took >15 min with ~12 s of CPU time. Fixed by 32-way parallel reads in
   `data/manifest.py` and `data/masks.py`; the audit now runs in ~30 s.
2. **dHash alone as a near-duplicate test.** 70,062 candidate pairs from 10,015
   images. Fixed by pixel confirmation (MAD <= 4/255 and r >= 0.985), leaving
   21 real pairs.
3. **Size-first split assignment.** Overall 70/15/15 but `vasc` split 114/6/22.
   Fixed with class-major apportionment.
4. **`modal.Image.add_local_*` before `.env()`.** Modal rejects build steps
   after local-file mounts; all `add_local_*` calls must come last.
5. **Upstream config is JSON5.** `json.load` fails on comments and trailing
   commas; a tolerant reader is required.
6. **Upstream checkpoint loading.** `GaussianDiffusion.__init__` omits
   `set_new_noise_schedule`, so diffusion buffers are absent and strict
   `load_state_dict` fails. Call the schedule setter first.
7. **Upstream sampler collapses batches.** `continous=False` returns only the
   last image; take the final B rows of the `continous=True` trajectory.
8. **PIL atomic write.** Saving to `name.png.tmp` needs an explicit
   `format="PNG"`.
9. **Volume commits.** `vol.commit()` only at job end loses a long run on
   preemption; `modal_app._run` now commits every 60 s and streams logs.
10. **Over-broad app cleanup.** Stopping every `ephemeral` app also killed an
    unrelated ViT sweep. Stop apps by explicit id only.

## Blockers (documented, with evidence)

- **DERMAHAIR**: Kaggle credentials absent, so F04 is blocked and the synthetic
  fallback is used. Consequence: 186 held-out test pairs, wide CIs.
- **Hair annotations**: none independent, so the screening threshold is
  NOT VERIFIED against real hair labels.
- **Licences**: HAM10000 is CC BY-NC 4.0; DM-AHR's README (CC BY-NC 4.0) and
  LICENSE (Apache-2.0) contradict each other. Commercial use unresolved.

## Post-delivery alignment pass

The client supplied the proposal (`DM-AHR-ViT_Skin_Lesion_Classification_(2).docx`)
and asked for the results to be checked against it, plus presentation material for
a supervisor discussion.

Found and fixed two gaps where a required deliverable was silently absent:

- **Wilcoxon tests were never computed.** `wilcoxon_group_paired` existed and was
  unit-tested, but `scripts/09_stats.py` hard-coded `wilcoxon_p_raw` to NaN. All
  endpoints now carry group-aggregated Wilcoxon p-values with Holm correction
  (decision log D17).
- **Explainability endpoints never reached the statistics.** The XAI CSVs had no
  `group_id`, so `xai_rows()` returned nothing. Added at generation and backfilled
  from `mask_manifest_x1.csv`. The stats table grew from 14 rows / 3 endpoints to
  20 rows / 5 endpoints.

Also added: a "Compute environment" section (Modal, real versions) and a
"How the results bear on the three hypotheses" section, both generated from
artifacts; decision log entries D14-D16 for the Colab, augmentation and
class-balancing divergences; `docs/CODE_GUIDE.md`; and two notebooks.

Verified: 28 CPU tests pass, notebook 1 executes with zero errors, 14/14 gates
still pass (G11 now rows=20, endpoints=5).

## Next step

Nothing outstanding. A faithful Arm C requires the full training and sampling
budget (decision log D1, D12); everything else is reproducible from
`notebooks/02_pipeline_reproduction.ipynb`.

## 2026-11-12 - Released-checkpoint arm evaluated; reconstruction proven

The sandbox was wiped mid-session, so this phase started by re-establishing the
new Modal account rather than from the old one.

- **Uploads were already complete** on `dmahr-vit-vol` in the new account
  (`motog5g987`): manifests, `processed/Creleased`, `synth`, ViT checkpoints,
  predictions and logs. `data/raw/isic_212`, `processed/B` and `processed/Astar`
  were missing and have been copied across from the old account.
- **Reconstruction verified exactly.** The reconstructed data package squashed
  images to a square at eval. Sweeping resize sizes against the recorded A/42
  run found the original pipeline: resize 255 (`int(224 * 1.14)`) then centre
  crop 224. With it, A/42 reproduces 1,502/1,502 predictions, a maximum
  probability difference of 0.0 and identical macro-F1 (0.7510451247030895).
  `scripts/21_verify_reconstruction.py` automates the check (decision D23).
- **Creleased evaluated** on all three seeds: macro-F1 0.708 / 0.688 / 0.743,
  mean 0.713 ± 0.028 full and 0.712 ± 0.029 hair-present. XAI ran for all three
  seeds. The first evaluation used the wrong transform and was discarded and
  re-run.
- **Image quality** now scores all four conditions on the 186 held-out pairs:
  B 35.732 / 0.918, Creleased 27.076 / 0.703, hairy input 22.127 / 0.520,
  C 14.292 / 0.074. Creleased clears the >=hairy+3 dB rule by 4.95 dB but sits
  8.66 dB behind classical inpainting.
- **Exploratory statistics** (`statistical_comparisons_exploratory.csv`):
  A-Creleased +0.038 (95% CI +0.005 to +0.071, Holm p=0.048, dz 0.05,
  negligible); B-Creleased -0.015 (CI -0.049 to +0.019, Holm p=0.400). The
  released checkpoint does not beat classical removal. The pre-registered
  `09_stats.py` arm list is untouched.
- **Gates.** Acceptance: 13 pass, G4 blocked (no leakage-controlled diffusion
  training run at a realistic budget - unchanged, decision D1/D12). Deliverable
  gates: 7 of 8 pass; V7 fails only because its PDF evidence lived in a local
  `/tmp/verify` scratch directory that the sandbox wipe removed, and no
  LibreOffice/pymupdf is installed to re-render. The three .docx deliverables
  themselves are tracked in git and copied to the volume.

## Next step

Nothing outstanding on the research question. Remaining known gap: our own
Arm C is a failed replication (inverted noise-level signal fixed; the fixed run
still fails sampling at the budgets tried), and V7's PDF rendering evidence needs
a machine with LibreOffice.

## 2026-11-12 - Delivery package complete

- **Deliverable gates: 8 of 8 pass.** V7 now checks PDFs stored beside the
  .docx on the volume instead of a `/tmp` scratch directory, so the evidence
  survives a sandbox wipe. The three reports were rendered with LibreOffice:
  Preprocessing 10 pages, Results 8 pages, Code Guide 14 pages.
- **Acceptance: 13 of 14 pass, G4 blocked.** G4 is the only non-pass and it is
  a documented blocker, which the criteria allow: no leakage-controlled
  diffusion training run exists at a realistic budget (D1, D12). The released
  checkpoint arm answers the DM-AHR question that G4 would have answered.
- **Inventory refreshed** to 295 entries including the Creleased artifacts.
- **Handover package (criteria section D)** is present: source and configs,
  `requirements.lock`, README with Modal commands and `modal volume get`
  retrieval lines, manifests and frozen splits, licence audit, DullRazor and
  DM-AHR scripts, 15 ViT checkpoints plus the diffusion checkpoint, run
  registry, per-image predictions, classification tables, PSNR/SSIM pair CSV,
  Grad-CAM and rollout outputs, statistical CSVs, final report in Markdown,
  DOCX and PDF, artifact inventory with SHA-256, and the research-only
  statement.

## Delivery caveats to state to the client

1. Arm C (our diffusion run) is a failed replication: its training script gave
   the network an inverted noise-level signal. The released-checkpoint arm
   (Creleased) is the only diffusion arm with usable hair removal; it does not
   beat classical removal or original images, its sampling routine is not
   reproducible from this repository, and its training data is unverified.
2. DERMAHAIR was unavailable, so image quality uses 186 synthetic pairs and the
   hair detector is unvalidated on real hair.
3. Licensing is unresolved: HAM10000 is CC BY-NC 4.0 and the DM-AHR repository
   contradicts itself between README and LICENSE. Commercial use needs a rights
   decision.
4. Single public dataset, research prototype only, not clinically validated.

## 2026-11-13 - One-step reconstruction diagnostic

Ran `scripts/25_oneshot_diagnostic.py` on 100 validation pairs to separate
"weights never learned" from "sampler is broken". Released and our checkpoints
were both scored on one-step x0 reconstruction at t = 50, 200, 500, 1000, 1500,
1900, with a zeroed-condition ablation.

- Ours reaches 31.54 dB at t=50 against a 22.11 dB do-nothing floor, so it has
  learned to denoise and the "never learned" explanation is ruled out.
- Ours is behind the released checkpoint at every timestep, by 7.0 to 9.3 dB in
  the low-to-mid range, which reads as incomplete convergence.
- Zeroing the conditioning barely changes our output at t=200 (delta 0.0234
  versus 0.1076), so our model uses the hair mask far less than the released one.
- Conclusion: more training should improve Arm C, but the released checkpoint's
  0.713 caps the realistic ceiling below the 0.750 baseline.

Report: `reports/oneshot_diagnostic_report.md`. Data:
`artifacts/logs/oneshot_diagnostic.json`.

### Correction: the diagnostic found a trainer defect, so the answer is no

An independent review challenged the "yes" conclusion. Following it up found a
real defect, and the answer is now **no**.

- The trainer fed the U-Net `t / num_timesteps` as the noise level. The sampler
  feeds `sqrt_alphas_cumprod_prev[t+1]`. The first increases with `t`, the second
  decreases: the encodings are inverted, not merely different.
- Measured epsilon-error under both encodings: the released checkpoint is 2.9x
  to 20.5x better under the sampler encoding at every timestep; ours is about
  10x better under `t/T` at every timestep. `artifacts/logs/noise_convention_check.json`.
- Zeroing the conditioning image changes the released model's error by 3.3x to
  4.8x, ours by 0.97x to 1.8x. Ours barely uses the hair mask.
- Fixed `src/dm_ahr_vit/diffusion/train.py` to mirror upstream `p_losses`, added
  `tests/test_noise_level_convention.py` (32 tests pass), and fixed
  `PairedDataset` to re-root manifest paths so training runs on any volume.
- Verified the fixed trainer runs: overfit job completed 500 iterations, loss
  0.185 to 0.082, checkpoint saved.
- Earlier report errors corrected: the 22.11 dB floor was applied at every
  timestep when the correct per-t baseline at t=50 is 28.1 dB, and the
  "loop amplification" comparison has been withdrawn.

**Consequence: training to 660,000 on the old trainer would have reproduced the
defect. Any retraining must start from scratch with the fixed trainer.**


## 2026-11-13 - Arm C retrain stopped; reports corrected

See decision log D30. The fixed trainer was tested on validation pairs only; the 100,000-iteration continuation was stopped at 56,300. The retracted "undertrained" diagnosis was removed from the final report, Word reports, PDFs, code guide and README. Deliverable gates 8 of 8 and acceptance 14 of 14 pass on the Modal volume. The 186 test pairs were not touched.

## 2026-11-13 - Rebuilt diffusion arm (Cv2): Stages A, B, C complete

- Stage A: partial-noise sampler passes on validation pairs (+9 dB at t0 600 and 1000); the positive control missed its bar twice and is recorded as such.
- Stage B: real strands harvested from train/validation photos (1,893 usable layers), fine-tune of 20,000 iterations. The pre-registered gate was **not met** (ratio 1.95 and 1.57 against 2.0; composite rule +0.14 and +0.15 against +0.20). Dense-hair validation sheets show removal (agent-reviewed). See D33, D34.
- Stage C: Cv2 sampled once (8,993 images + 186 test pairs), three ViT seeds trained and evaluated once, statistics with the A* control. Macro-F1 0.720 ± 0.021, inconclusive against A, B and A*; PSNR 6.55 dB below DullRazor on synthetic pairs. See D35 and `reports/stageC_results.md`.
- Reports updated: final report, client summary, Results_Report and Code_Guide_Report (docx and pdf), README, CODE_GUIDE. Inventory extended with `scripts/47_inventory_append.py`.
- Open items: none required by the protocol. Optional next step (client decision): higher-resolution model or paste-back of original pixels outside the hair, and more than three seeds.

## 2026-11-13 - Stage D (full-resolution paste-back) failed its validation gates; second-opinion brief written

- Stage D (`reports/prereg_v3_pasteback.md`, D36): variant `coarse` 31.76 dB / SSIM 0.831 (fails D1, D2); variant `thin` 33.33 dB / 0.846 (passes D1, fails D2 at 0.90). Stop rule applied; no Cv2p image built; no test image or pair read.
- Pending owner decision: (1) hybrid with classical full-resolution inpainting as the fill, labelled a hybrid; or (2) 256 px diffusion training. See section 11 of the brief.
- `reports/SECOND_OPINION_BRIEF.md` written for an independent reviewer (D37). The Word/PDF reports, README and final report describe Stages A to C and do not yet mention Stage D.

## 2026-11-13 - Stage E: response to the independent review

- Pre-registered (e3d3ef6), then run: 20 extra-seed ViT evaluations (A, A*, B, Cv2 at seeds 7, 11, 17, 23, 31), pooled two-level-bootstrap analysis, composite/real-photo/condition-usage/residual-hair checks, human-review kit. Results `reports/stageE_results.md`, decision D38.
- Eight-seed macro-F1: A 0.741, A* 0.728, Cv2 0.722, B 0.693; only A over B established; minimum detectable difference 0.04 to 0.05.
- Open: human ratings of `artifacts/review_kit/` (needs a person). Real-photo hair removal remains unvalidated.

## 2026-11-13 - Client review points: verification pass, Milestone 1 package (D39)

- Verified the reviewer's claims against files; corrected premises are in `reports/milestone1_diffusion_diagnosis.md`. DERMAHAIR still blocked (no Kaggle login; unauthenticated download 404).
- New validation-only checks: `scripts/57_paper_t10_check.py` (released checkpoint at the paper's quoted T = 10: no reproduction) and `scripts/56_xai_registration_check.py` (lesion masks are not in the model's frame, differently per arm).
- Correction notices added to `reports/stageE_results.md` (section 6), `reports/final_research_report.md`, `reports/client_summary.md`. The Word/PDF reports and their generator scripts were NOT updated and still carry the superseded explanation reading: do not send them.
- Plan and timeline: `reports/client_plan_and_timeline.md`. Nothing trained, nothing re-scored on the test set.
- Open: Kaggle login or dataset copy; approval for the learning-curve run; checkpoint destination; human ratings of `artifacts/review_kit/`.

## 2026-11-14 - Client asks completed on the icysolutionscorp Modal account (D40-D46)

- State at hand-over from the previous session: the corrected explanation analysis and the learning-curve run were unfinished (no commit of results; credits exhausted). Checked against the branch: geometry module, gates V9-V11, spend and export scripts, reproduction script and learning-curve tooling were committed; test-split explanation runs for C and Creleased (five of 38) and the DERMAHAIR result were missing.
- Volume `dmahr-vit-vol` of the second account was downloaded (all checkpoints, logs, predictions) and the pieces needed for new jobs were uploaded to the icysolutionscorp account; arm C images came from the first account.
- Done: all 38 test-split corrected explanation runs, statistics (`scripts/59_xai_stats.py`), DERMAHAIR reproduction (`scripts/62_dermahair_repro.py`, result in `artifacts/logs/dermahair_repro.json`), results report regenerated, paper generated (`scripts/80_build_paper.py`), final-status block (`scripts/82_final_status.py`), checkpoint export with hashes (`reports/export_manifest.csv`), spend log, gates, secret scan.
- Not done, by rule: own diffusion training on DERMAHAIR (Step 2 applies only if the released checkpoint reproduces; see D42), the learning-curve continuation (snapshots beyond 55k were never evaluated; the `dmahr_lc*` runs stopped at 70k), Colab notebooks (D43).
- Open for a person: human ratings of `artifacts/review_kit/`; the licence question (HAM10000 CC BY-NC 4.0; DM-AHR README and LICENSE contradict each other).

## 2026-11-17 - Final fix round (D50-D54): paper/report corrections, gates V15/V16, optional arms

- Restored A_seed42 from 10 uploaded parts; in-container SHA-256 + torch.load verified (D50).
- Code edits (all locally validated): Table 8 bracket from unrounded per-seed diffs, 3 dp, A-Cv2 = 6 of 8; H3 direction and �3.1/Limitations wording; per-arm transform table from geometry constants (57.9% vs 77.2%); [14] citation for 20,000 iterations; off-centre finding in abstract/discussion; Results Report section 6 H3 verdict + "3 seeds" labels + computed model count; notebook wording in README/CODE_GUIDE/Results Report. New gates V15 (seed-count) and V16 (stale-phrase list).
- Verified locally: `tests/test_paper_build.py` 3 passed; `tests/test_astarfov_build.py` 2 passed; paper and Results Report build cleanly; V16 PASS. V15 will PASS once Research_Paper.docx is regenerated (the tracked copy still has the old [5 of 8]).
- New: `scripts/02b_astarfov_build.py`, `scripts/62b_dermahair_dullrazor.py`, `reports/prereg_astarfov.md`, Modal entrypoints (astarfov_build, astarfov_pipeline, pooled_run, dermahair_dullrazor); arm-list edits in 06/07/53/55.
- NEXT: commit; run item 8 (CPU DullRazor on DERMAHAIR) and item 9 (A*-fov build -> 8-seed train/eval -> 53/55 rerun) on Modal with Tee logs; regenerate reports/docx/PDFs; in-container gates (expect 18/18); pull deliverables; clean parts; final commit/push.
- Spend: ~$24.60 of $60 already recorded; item 9 budget ~$3 (authorized).

## 2026-11-17 - Audit revalidation Phases 3-6 (in progress)

- Phase 3 (Modal, CPU) PASS: 395 independent labelled images split 197 TUNE / 198 HELD_OUT (sha 3fe3f2c...); retuned detector config sha256 9b2226e2..., held-out image specificity 0.923 vs old 0.038, pixel Dice 0.420 vs 0.302. HAM hair-present rate 5.76%/7.39%/7.26% (train/val/test). Scripts: modal_phase3.py. Log: artifacts/logs/modal_runs/phase3_detector_retune__CPU.log.
- Phase 4 (Modal, A100-80GB) PASS: v2 re-screen 622 hair present / 9,393 absent; Cv2 re-sampled (622 outputs, 2758.7 s); 9 retrainings B/Astar/Cv2 x {42,123,2026} all exit 0 under /vol/phase4/artifacts. Old artifacts untouched. Script: modal_phase4.py. Log: phase4_rerun_arms__A100-80GB.log.
- Phase 5 (Modal) PASS: 400 held-out synthetic pairs (standard + hard renderers) from the frozen test split; 400 Cv2 cleanings; H1 PSNR/SSIM at 128px and native policies; DERMAHAIR 250 pairs descriptive only (psnr 25.5 dB; provenance unknown, NOT independent evidence). H1 quality re-run with the SAME retuned detector as Arm B (D56). Outputs on dedicated volume: image_quality_v2.csv, dermahair_psnr_ssim_v2.csv, phase567_notes.md. Logs: phase567_h1_h2_xai__A100-80GB.log, phase5_quality_retuned__CPU.log.
- Phase 6 (Modal, A100-80GB) RUNNING: retrained A at 42/123/2026 (originals absent except 42, D57), evaluated all 4 arms x 3 seeds (36 prediction/metric files), running corrected XAI (last-block ln_1 + patch grid, off-centre) then aggregation. Scripts: modal_phase6.py, phase6_stats.py. Log: phase6_v2_eval_xai_stats__A100-80GB.log. Stats module local tests: tests/test_phase6_stats.py 3 passed; pyflakes 0.
- NEXT: Phase 6 aggregate tables; Phase 7 final docs/report integration; remaining 5 seeds (7/11/17/23/31) training+eval; commit/push scripts + ledgers.
- Blockers: none. Note A/123, A/2026 checkpoints were absent on the volume and were retrained, not fabricated.

## 2026-11-17 - Iteration decision (pre-registered, validation-only)

- Rule committed BEFORE any run (`reports/iteration_rule.md`, 9255474): GO only if all four gates hold; hard cap USD 10; validation data only; test set never read.
- Scripts + cost log committed BEFORE running (5533910 and follow-ups). Five early GPU attempts failed on real path/size/hash bugs; each fixed and re-run, never bypassed. Total spend ~USD 0.54 (0.5% of cap) in `reports/iteration_cost_log.md`.
- Step 1 (free): `dmahr_train.json`/`dmahr_v2_train.json` hold only summaries; history in `dmahr_v2_train_log.json`. Last-20k val-L1 slope -0.112/1k (PASS by rule) but best at 13k and last-5k rising (+0.161/1k); train/val gap mean -0.00065.
- Step 2: validation synthetic pairs regenerated deterministically from raw val images (archived assets absent on this volume; val_pairs_hash 7043ff... matches archived). Three available snapshots scored fp32 with committed sampler: base50k +9.730 dB (CI 9.110-10.320), ft_v2/70k +10.209 dB (CI 9.589-10.834), released ~725k +6.853 dB (CI 6.447-7.313). Paired: ft_v2-base50k +0.479 dB (CI 0.186-0.769, p 0.0012); released-base50k -2.877 dB (CI -3.295 to -2.466, p 0.0002). Checkpoints 25k/55k absent -> archived-only, no per-pair CI.
- Gates: (a) PASS with caveat; (b) FAIL (no doubling with per-pair CI; long-horizon evidence negative); (c),(d) NOT RUN (decision already STOP). Verdict STOP. Steps 3-4 not launched.
- Output: `reports/iteration_decision.md`, `reports/iteration_decision/` tables, `artifacts/figures/iteration_curve.png` (agent visually reviewed).

## 2026-11-17 - Eight-seed extension complete; deliverable ZIP refreshed

- The pre-existing 8-seed job finished (EXTRA_EXIT=0): 20 trainings + 20 evals + 20 XAI runs all exit 0; aggregation produced 64 classification rows over 8 seeds. Tables pulled to reports/real_hair_validation/v2/phase6*_v2_8seed.csv (separate files, 3-seed tables preserved).
- 8-seed result agrees with 3-seed: no Holm p < 0.05 on full test; hair-present A-Cv2 +0.127 (Holm 0.111) and B-Cv2 +0.090 (Holm 0.111) not significant after correction.
- Updated audit_v2_integration.md section 8, the edited client docx (regenerated from the pristine backup so findings are not duplicated), numbers_audit.md (41 checks, all pass) and the deliverable ZIP at C:\Users\saadq\Downloads\DM-AHR-ViT_Full_Deliverables.zip (69 files, integrity OK).

## 2026-11-28 - Client evidence pack produced

- Responding only to the client's four evidence requests, no model or result changes. Scripts committed before run (modal_evidence.py).
- Point 1: ran the authors' own Model.create_model/test(continous=True), 2000 steps, fp32, on the first 10 deterministic DERMAHAIR pairs and compared with our adapter on the same pairs. Outputs are pixel-identical: max abs diff 0, mean abs diff 0, both mean PSNR 33.895 dB. Config/normalization/checkpoint hashes recorded in point1_summary.json; 40 before/after/reference PNGs and CSV in reports/client_evidence/.
- Point 2: 20 HAM10000 validation images with X1 lesion masks, frozen retuned detector (kernel 11, blackhat 24, tophat 24, min_area 40, dilate 3x3 x2) + frozen DullRazor (telea radius 3, mask_dilate 3x3 x1). 20-panel before/after sheet, 60 PNGs, lesion-change CSV. Mean lesion pixels changed >10/255 = 4.4%, mean change = 1.36/255. Agent visually reviewed the sheet: lesions preserved, hair removed where present.
- Point 3 and 4: written evidence notes point3_training_iterations.md and point4_split_and_labels.md using existing files.
- All 110 evidence files added to the deliverable ZIP (now 180 files, integrity OK). numbers_audit.md now 44/44 checks pass including the two new evidence summaries.

## 2026-11-28 - Full IEEE-style research paper generated

- Used the research-paper-writer skill (npx skills use ... --skill research-paper-writer); read SKILL.md, writing_style_guide.md and ieee_formatting_specs.md in full from its supporting directory before writing. Followed IEEE two-column A4 layout, Times New Roman 10pt, numbered sections, numbered citations, 24 references, tables/figures with captions, formal third-person voice.
- Built artifacts/reports/Full_Research_Paper.docx from verified artifacts via scripts/94_build_full_paper.py: 8 tables, 5 figures, 24 references, all sections including explicit client-evidence subsection and artifact appendix. Every quantitative claim read from a CSV/JSON; negative results reported as findings.
- Rendered PDF with LibreOffice on Modal (modal_render_paper.py): 6 pages, 432,576 bytes. Visually inspected page 1 (artifacts/reports/full_paper_page1.png): title, full-width abstract, correct two-column body, citations.
- Added both files to the full deliverable ZIP under research_paper/ (182 files, integrity OK).
- Author names and affiliation left as Anonymous / withheld rather than invented.

## 2026-11-28 - PDF character encoding fixed

- The full paper PDF contained mojibake (â€“ etc.) because the source script held double-encoded dash characters in the 24 references and body text. Normalized the generator script to pure ASCII, rebuilt DOCX and re-rendered PDF on Modal.
- Verified: 8 pages, 819,728 bytes, zero characters above ASCII 127 in extracted PDF text, all appendices A-E present, 12 tables and 7 figures intact.

## 2026-11-30 - Final round (pre-registered, validation only)

- Pre-registration committed before any new test run (c2849c9): endpoints, validation-only choices, test once per frozen checkpoint, cost estimate ~USD 1.39 with a 5 USD soft cap.
- W2 mask-restricted paste-back: validation REAL photos (120 images) with retuned detector masks; grid tau {8,16,24,32} x dilate {0,1}; frozen tau=32, dilate=0, 99.62% of original pixels preserved, 0.38% mask fraction. No test data used for the choice.
- W5 explainability: seed-level Grad-CAM at last block, rollout, insertion/deletion AUC, lesion-masking confidence drop, on 60 validation then 200 test images once per checkpoint. Test lesion-masking drop A 0.104, B 0.132, A* 0.053, Cv2 0.076. Mean-map figures generated.
- W4 (lesion-grouped CV) NOT RUN: would need diffusion retraining per fold or non-HAM training data; cost exceeds the cheap cap. Recorded in the pre-registration with the reason.
- Paper rebuilt with Appendix F for these results; 14 tables, 8 figures, 24 references, 9 pages, no client language, no mojibake. Added to ZIP.

## 2026-11-30 - MDPI-template paper

- Built artifacts/reports/MDPI_Research_Paper.docx/.pdf following the attached MDPI template: A4 single column, Palatino, citation header, Article line, two-line title, author/affiliation block, numbered abstract, Keywords, numbered sections, MDPI References, and back-matter (Author Contributions, Funding, IRB, Data Availability, Conflicts of Interest).
- All quantitative content read from verified artifacts; same null/negative findings. 8 pages, 9 tables, 5 figures, 24 references. Normalized source to ASCII to remove mojibake; verified PDF has zero non-ASCII characters. Visually inspected page 1.
- Added both files to the deliverable ZIP under research_paper/.


## 2026-11-30 - Publication-readiness revision (editorial/statistical audit only)

- No training, fine-tuning, checkpoint change or new GPU inference. Only CPU-side re-aggregation of existing per-pair CSVs and the run registry.
- Reconciled detector counts (402/7011 train, 111/1502 val, 109/1502 test, 622/10015 total), matched 704-pair DERMAHAIR comparison (released 35.24 dB, Cv2 25.34 dB, retuned DullRazor 25.29 dB), eight-seed A* controls, A drift, external real-hair proxies and GPU-hours/cost. Machine-readable: artifacts/logs/final_reconciliation.json.
- Rebuilt scripts/94_build_full_paper.py (backup .pre_revision.py) with corrected stop reason, verdicts, methods detail, Appendix G, verified DOIs and layout fixes. Re-rendered PDF on Modal: 14 pages, 19 tables (Roman I-XIX), 8 figures, 24 references. Original PDF preserved as artifacts/reports/Full_Research_Paper.pre_revision.pdf.
- All 14 pages visually inspected; 14/14 assertions pass (artifacts/logs/paper_qc_report.json). Added reports/final_numerical_reconciliation.md, reports/paper_defects.md, reports/paper_qc_pages.md; refreshed the deliverable ZIP.

## 2026-12-01 - Final nine publication fixes (validation-only)

- No training or checkpoint change. New inference-only Modal job ran per-image Grad-CAM border diagnostics on 12 validation images and rebuilt Fig. 6 from 20 hair-flagged validation images (seed 20261130, pool 111). Pre-specification committed first in reports/gradcam_border_prespec.md.
- Border cause criterion not met (5/12 edge-dominated, 0/12 token outliers, 4/12 artefact support, 7/12 lower patch-grid ratio). Primary Grad-CAM called uninterpretable and excluded from H3 in abstract, XAI results and discussion.
- Reconciliation updated with synthetic/test overlap (16/109), geometry-matched random-patch baseline, Holm floor (<0.0004), border counts and Fig. 6 selection.
- Generator patched: abstract conjunction, pre-specified terminology everywhere, VI.C contextual statement, Fig. 6/7 method citations, duplicate cost row removed and lower bound stated, [21] cited and [6]/[7]/[8] separated.
- Rebuilt DOCX/PDF: 14 pages, 19 tables (I-XIX), 8 figures, 24 references. scripts/check_paper_gates.py added: G-PHRASE PASS, G-XREF PASS. qc_pdf.py: all content assertions PASS. All 14 pages re-inspected.
- Updated reports/final_numerical_reconciliation.md, reports/paper_defects.md, reports/paper_qc_pages.md and decision log D39; refreshed deliverable ZIP.

## 2026-12-01 - Third-round final consistency fixes

- No training or checkpoint change. Exact-string patching only; structural verification added (DOCX table/figure counts before rendering).
- Terminology definition centralised, H3 verdict changed to not testable here, border pilot labelled, Fig. 5 precision stated, Appendix A pointer corrected, paste-back table deleted because no PSNR/SSIM artifact exists, [3] qualified as US data, [21] URL checked.
- Rebuilt DOCX/PDF: 14 pages, 18 tables (I-XVIII), 8 figures, 24 references. Gates G-PHRASE/G-TERM/G-XREF PASS; all PDF content assertions PASS. Updated reconciliation, defect and QC reports; refreshed ZIP.

## 2026-12-01 - Final submission-ready revision

- Five pre-registered experiments completed on GPU/CPU within the USD 8 cap; measured new spend $5.17. No training or checkpoint change.
- Manuscript 15 pages, 18 tables, 8 figures, 25 references; supplement 6 pages with cost, artifact index and all new evidence tables. All gates pass; all pages inspected.
- Added declarations, availability, ethics, contributions/AI disclosure, cover letter, CLAIM checklist and changelog. Venue, authorship and archived DOI remain client decisions.

## 2026-12-01 - Reviewer-pass final corrections

- No model or checkpoint change. Manuscript 15 pages, 19 tables, 8 figures, 25 references; supplement 8 pages. All four gates and all PDF content assertions pass. Venue, authorship, archived DOI, ethics determination and licence resolution remain client decisions.


## 2026-12-01 - Second reviewer pass

- No model or checkpoint change. Manuscript 15 pages, 19 tables, 8 figures, 25 references; abstract 219 words. Five verification passes completed over the rebuilt PDF.
- Automated checks: G-PHRASE, G-XREF, G-ABSTRACT, G-VERDICT PASS; all PDF content assertions PASS; artifact-to-PDF numeric audit PASS.
- Venue, authorship, archived DOI, ethics determination and licence resolution remain client decisions.


## 2026-12-01 - Manuscript cleanup of internal development disclosures

- Removed internal failure narrative from the manuscript only. Reported numbers, null verdicts and all artifacts unchanged.
- Rebuilt 15-page PDF: 19 tables, 8 figures, 25 references, abstract 219 words. G-PHRASE, G-XREF, G-ABSTRACT, G-VERDICT PASS; PDF QC PASS; numeric audit PASS.

## 2026-12-01 - Final two text deletions

- Deleted the two remaining submission-instruction sentences on page 15. Rebuilt 15-page PDF; all four gates, PDF QC and numeric audit PASS.
