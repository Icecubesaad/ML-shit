# Compute plan — final revision (measured before the >USD 2 job)

Benchmark: `experiments/final_round/modal_benchmark_final.py`, A100-80GB, 8 DERMAHAIR pairs
and 96 ViT images. Measured:

| Operation | Measured seconds | Unit |
|---|---:|---|
| DM-AHR 50-step respaced, 128 px condition | 1.881 | per 8 images |
| DM-AHR 50-step respaced, authors' 16 px condition | 1.140 | per 8 images |
| DM-AHR full 2,000-step | 38.137 | per 4 images |
| ViT forward, one seed | 0.245 | per 96 images |

Price basis: A100-80GB $0.000694/s (provider page, 11 Nov 2026). No other GPU type used.

| Job | Units from benchmark | Estimated seconds | Estimated USD |
|---|---|---:|---:|
| E1 authors' 16 px condition, 2,000 steps, 704 pairs | 704/4 × 38.137 | 6,712 | 4.66 |
| E1 authors' 16 px condition, 50 and 10 steps | 2 × 704/8 × 1.14 | 201 | 0.14 |
| E2 Cv2 t0 sweep, 4 values × 352 tuning pairs, 50 steps | 4 × 352/8 × 1.88 | 331 | 0.23 |
| E2 Cv2 held-out, 352 pairs, 50 steps | 352/8 × 1.88 | 83 | 0.06 |
| E4 Cv2 cleaning, 3,004 synthetic-haired test images | 3004/8 × 1.88 | 706 | 0.49 |
| E4 ViT forward, 8 seeds × 9,012 inputs | 8 × 9012/96 × 0.245 | 184 | 0.13 |
| E3 gate certification | existing fp32 per-pair CSVs, CPU | 0 | 0.00 |
| E5 detector sweep | existing labelled CSVs, CPU | 0 | 0.00 |

Estimated GPU total ≈ USD 5.71, within the USD 8 cap. DullRazor and renderer work is CPU and
uses the same Modal container; CPU-only seconds are logged but not priced. If a job exceeds its
estimate by more than 20% it is stopped and the deviation recorded before continuing.
