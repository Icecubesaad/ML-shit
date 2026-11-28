# Point 3: diffusion training iterations (evidence, no new work)

## What was actually run

| Run | Iterations | Best validation L1 | Wall seconds | Evidence file |
|---|---:|---:|---:|---|
| Repaired base generator | 20,000 | 0.017660 | 1225.9 | `artifacts/logs/dmahr_train.json` |
| v2 fine-tune on real strands | 20,000 | 0.012161 | 672.7 | `artifacts/logs/dmahr_v2_train.json` |
| Full per-1k history (v2) | 1,000 to 20,000 | best at 13,000 | 672.7 | `artifacts/diagnosis/dmahr_v2_train_log.json` |

The deployed Cv2 sampler uses the repaired base generator trained to **50,000** iterations
(`artifacts/exports/diffusion/repaired_trainer_iter050000_gen.pth`) plus a **20,000**-iteration
fine-tune (`cv2_sampler_dmahr_v2_final_gen.pth`). That is about **70,000 total**, not 560,000.

The "~56,000 iterations" figure comes from an earlier continuation run that stopped at about
56.3k and was never evaluated. **Its checkpoint is absent from this account's volume.**
`NOT VERIFIED`: the artifact cannot be produced here; the reason is recorded in
`reports/decision_log.md` and `reports/final_research_report.md`.

## Why we did not train to the published 660,000

A decision rule was committed **before** any run for this task (`reports/iteration_rule.md`,
git commit `9255474`), with a USD 10 hard cap and validation-only data. All scripts were
committed before execution. The rule required four gates to all pass before continuing.

Observed validation evidence, same 50 synthetic pairs regenerated deterministically from raw
validation images (pair hash `7043ff36...`, matching the archived run), fp32, committed sampler
(t0=600, 50 strided DDIM steps):

| Checkpoint | Partial-noise PSNR gain over hairy input | 95% paired CI |
|---|---:|---|
| base 50k | +9.730 dB | 9.110 to 10.320 |
| fine-tuned ~70k | +10.209 dB | 9.589 to 10.834 |
| released ~725k | **+6.853 dB** | 6.447 to 7.313 |

Paired comparison, released minus base50k: **−2.877 dB** (95% CI −3.295 to −2.466,
10,000 lesion-group resamples, p floored at 0.0002).

Archived curve on the same pairs: 25k +8.340 dB, 50k +9.294 dB, 55k +8.637 dB, so quality
peaked at 50k and then fell. Validation L1 bottomed at iteration 13,000 and the last 5k of the
logged history are rising (+0.161 per 1k iterations).

Verdict: **STOP**. Gate (b) failed (no doubling pair with per-pair CI; the only long-horizon
checkpoint is significantly worse), so GO was impossible regardless of the other gates.
Total spent: about USD 0.54 of the 10.00 cap, logged per job in `reports/iteration_cost_log.md`.

Full tables, the curve plot and the cost log are in `reports/iteration_decision.md` and
`reports/iteration_decision/`. Step 3 and step 4 of that task were not launched because a STOP
verdict had already been reached.

## If 660k is still required

It needs explicit budget approval and an acknowledgement that the validation evidence above
predicts it will make this endpoint worse, not better. Our recommendation is not to run it.

All numbers above are read from files; none were typed by hand. The test split was never read
for this decision.
