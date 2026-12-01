# CLAIM checklist (Claim, Link, Audit, Interpretation, Modification)

Every headline claim in the manuscript is checked against a generated artifact. A blank cell means the claim must not appear.

| Claim | Artifact link | Audit | Interpretation | Modification since pre-registration |
|---|---|---|---|---|
| Frozen lesion-grouped split, zero overlap | `artifacts/logs/data_audit.json`, `splits.sha256` | split hash unchanged | Confirmatory design | none |
| Detector specificity 0.923 / sensitivity 0.570 on held-out independent images | `hair_detector_heldout_metrics.csv` | recomputed from held-out half | Detector property, not ground-truth prevalence | old sensitivity 1.000 reported explicitly |
| H1 mixed / benchmark-dependent | `phase6_h1_quality_v2.csv`, E1/E2 artifacts | paired contrasts with CIs | No global superiority claim | E1/E2 added |
| H2 inconclusive and underpowered | `phase6_statistical_comparisons_v2*.csv`, E4 artifact | Holm-adjusted p and MDD | No "no effect" claim | E4 added, labelled exploratory |
| H3 not testable here | `phase6_xai_summary_v2.csv`, border pilot artifacts | seed-spread rule, pilot counts | Primary Grad-CAM excluded | rollout discard-ratio check added |
| Published 41.04 dB not reproduced at 128 px | `dermahair_repro.json` | 35.24 dB, 704 pairs | Condition mismatch disclosed | E1 authors'-condition result added |
| Stop decision procedural, not evidence that more training is worse | `iteration_decision.md`, E3 artifact | gate (b) re-certified | STOP, not executed | deviation for absent checkpoints recorded |
| External real-hair proxies | `method_summary.csv`, paired bootstrap CSV | proxy CIs | No image-quality or clinical superiority claim | none |
| Licence caveat | `license_audit.md` | README/LICENSE conflict | Commercial use unresolved | none |
