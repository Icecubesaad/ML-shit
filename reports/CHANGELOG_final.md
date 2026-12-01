# One-page changelog — final submission-ready revision

All changes are generated from artifacts; no experimental number was typed by hand.

- Pre-registered all new endpoints, subsets, decision rules and interpretations in `reports/prereg_final.md` before any new run.
- Measured per-operation seconds on a small A100-80GB benchmark and wrote `reports/compute_plan.md` before any job estimated above USD 2.
- E1: released DM-AHR checkpoint run on the 704 DERMAHAIR pairs with the authors' 16 px-to-128 px condition at 2,000, 50 and 10 steps; per-pair PSNR/SSIM/LPIPS written to artifacts; decision by pre-stated 2 dB / 35.24 dB rules.
- E2: hash-based tuning/held-out split; Cv2 start time tuned on the tuning half only; DullRazor kernel/thresholds tuned at the operating resolution; held-out results with pair-level bootstrap CIs.
- E3: gate (b) re-certified from the existing fp32 per-pair snapshot outputs; 25k/55k checkpoints absent and recorded as a deviation; verdict STOP confirmed procedurally. Fig. 5 redrawn with one precision and error bars.
- E4: exploratory hair-added classification on all 1,502 test images with eight frozen Orig checkpoints; three inputs and two renderers; macro-F1 with the two-level bootstrap; labelled exploratory.
- E5: detector threshold sweep on the 197 tuning images; old versus retuned sensitivity and specificity reported; grid objective stated. Fig. 7 rebuilt to show dataset annotations beside detector masks after confirming the old caption was wrong.
- Text: III.C sensitivity direction and clean-target wording corrected; planned/exploratory labels unified; AdamW and LR-at-stopping stated; process-leak sentences removed; abstract shortened; descriptive arm names; no paths or internal IDs in captions.
- Statistics: family and raw-p columns added; bootstrap unit stated; power paragraph added; paired lesion-masking differences with CIs; off-centre table with CIs; eight-seed per-class table.
- Structure: cost and artifact-index appendices moved to a supplement; Appendix F fill deleted; new declarations, availability, ethics, contributions and AI-disclosure sections added.
- Gates: stale-phrase, cross-reference, abstract-word-count, verdict-consistency, split-hash, spend and render checks all run on the final build.


## Reviewer-pass changelog

- Fixed detector-statistic order, 7.3% interpretation, training-stop consistency across abstract/Table X/V.F/VI.C/Fig.5, classification-power endpoint, DERMAHAIR intervals, hair-added table and v1/v2 reanalysis language.
- Removed identity-bearing code link and manuscript placeholders; added anonymized availability and ethics-determination language; moved dense tables to an 8-page supplement with confusion matrices.


## Second reviewer pass

- Pre-corruption reference terminology; heterogeneous 50k-to-70k statement in V.F, VI.C and Fig. 5; abstract 7.3%, duplicate 41.04 and four-arm macro-F1; [24]/[25] citations; renderer 8-19.
- Repaired missing 224 px value, unclosed parenthesis, table column widths, repeated header and near-empty page; relabelled Fig. 8. Numeric audit script `experiments/final_round/audit_pdf_numbers_v9.py` added.


## Manuscript cleanup

- Deleted the defective-run row and paragraph, the inverted-encoding sentence, the paste-back gate paragraph, the absent-checkpoint threat bullet and the failed-jobs sentence. Added an absence check for the paste-back phrase to the PDF QC gate.
