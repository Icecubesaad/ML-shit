# Point 4: same split, same preprocessing, images match labels

All values below are read from `artifacts/logs/data_audit.json` and the acceptance report.

## Frozen split

| Item | Value |
|---|---|
| Client collection total | 11,720 images |
| Confirmatory cohort (C0) | 10,015 images |
| Extra images quarantined | 1,705 |
| Unique lesions / groups | 7,470 |
| Train / val / test images | 7,011 / 1,502 / 1,502 |
| Train / val / test groups | 4,597 / 1,436 / 1,437 |
| Fractions | 0.70 / 0.15 / 0.15 |
| Split seed | 42 |
| **Split SHA-256** | `fda56cf3c555e6d22f823510670e1392cd9b1b27778a50a831e68f1dd8d5be2b` |
| Protocol hash | `854c6da45d6bac6e12a34f3702816572a55529961265adbe48639a11584628a3` |

Split verification: `ok = true`, `problems = []`. Zero group overlap across splits.
`mixed_class_groups = 0`. 21 confirmed near-duplicate links were merged into lesion groups
before splitting.

Per-class image counts:

| Class | Train | Val | Test |
|---|---:|---:|---:|
| akiec | 229 | 49 | 49 |
| bcc | 360 | 77 | 77 |
| bkl | 769 | 165 | 165 |
| df | 81 | 17 | 17 |
| mel | 779 | 167 | 167 |
| nv | 4,693 | 1,006 | 1,006 |
| vasc | 100 | 21 | 21 |

Val and test per-class counts are identical because the 70/15/15 split is stratified by lesion
group and these class sizes round to the same group counts. The *images* are not the same: group
counts differ (for example bcc has 67 val groups and 68 test groups). Full explanation in
`reports/real_hair_validation/table4_reconciliation.md`.

## Images match labels

`metadata_comparison` in `data_audit.json`:

- `all_match = true`
- `total_matches = true`
- 10,015 total images, expected 10,015, all seven per-class counts match the published HAM10000 counts
- class counts: akiec 327, bcc 514, bkl 1,099, df 115, mel 1,113, nv 6,705, vasc 142
- `unique_lesions = 7,470`

Lesion masks (X1 tier): `all_present = 10,015`, `all_ok = 10,015`, `size_mismatches = 0`,
test masks 1,502 of 1,502.

## Same preprocessing across arms

- All arms use `src/dm_ahr_vit/data/dataset.py::ArmDataset` and the same
  `build_transforms(cfg, train=False)` from `configs/vit.json`. The only arm-specific choice is
  which image directory supplies the input (original for A, processed for B/A*/Cv2), which is
  the study variable.
- All arms are evaluated through the same `scripts/07_eval_vit.py`, same seeds, same frozen
  split, same checkpoint format.
- Unit tests `tests/test_data.py` check the fixed seven-class label order and zero group
  overlap. `tests/test_eval_geometry.py` and `tests/test_xai_registration.py` check that the
  evaluation transform and the explanation geometry use the same image/mask window.
- Acceptance report `artifacts/logs/acceptance_report.json` gates G2 and G3 both PASS with
  evidence paths and `overlap_free=True`, `class_counts_match=True`.

No arm received different split rows, different labels or a different classifier recipe.
