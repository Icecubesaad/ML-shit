# Client-requested evidence pack

Research prototype only. Not clinically validated and not intended for diagnosis or patient care.

| Client point | Files in this folder |
|---|---|
| 1. Released-checkpoint adapter, normalization, resize, sampling, authors' code comparison on 10 DERMAHAIR pairs | `point1_ten_pairs.csv`, `point1_upstream_vs_adapter_10pairs.csv`, `point1_summary.json`, `p1_*_authors_upstream.png`, `p1_*_our_adapter.png`, `p1_*_clean_reference.png`, `p1_*_hairy_input.png` |
| 2. DullRazor 20 before/after images, kernel and threshold values | `point2_dullrazor_20_before_after.png`, `point2_twenty_ham_val.csv`, `point2_dullrazor_lesion_change.csv`, `point2_summary.json`, `p2_*_before.png`, `p2_*_after.png`, `p2_*_hair_mask.png` |
| 3. Diffusion training iterations | `point3_training_iterations.md` (points to `artifacts/logs/dmahr_train.json`, `dmahr_v2_train.json`, `dmahr_v2_train_log.json`, `artifacts/logs/learning_curve/it*.json`, `reports/iteration_decision.md`) |
| 4. Same split, preprocessing, image-label match | `point4_split_and_labels.md` (points to `artifacts/logs/data_audit.json`, `acceptance_report.json`, `tests/test_data.py`, `reports/real_hair_validation/table4_reconciliation.md`) |

Supporting artifacts already in the main ZIP: `configs/dmahr.json`, `configs/sampling.json`,
`configs/dullrazor.json`, `configs/hair_screen.json`, `src/dm_ahr_vit/diffusion/dmahr_adapter.py`,
`third_party/dmahr/`, `artifacts/logs/dermahair_repro.json`, `artifacts/logs/dermahair_repro_pairs.csv`,
`artifacts/logs/dermahair_dullrazor.json`.

No model, weight, split, config or report number was changed to produce this pack.
