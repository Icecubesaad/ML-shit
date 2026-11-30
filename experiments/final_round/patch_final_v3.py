"""Publication-readiness edits to scripts/94_build_full_paper.py.

Match keys are taken verbatim from the preserved pre-revision generator, so only
the intended lines are replaced. New lines use @ placeholders for indentation:
@ = same indent as the first matched line, @@ = +4 spaces.
"""
from pathlib import Path

target = Path("scripts/94_build_full_paper.py")
backup = Path("scripts/94_build_full_paper.pre_revision.py")
s = target.read_text(encoding="utf-8")
orig = backup.read_text(encoding="utf-8").split("\n")


def oblock(a, b=None):
    return "\n".join(orig[a - 1:(b or a)])


def rep(old, new):
    global s
    assert old in s, f"MISSING:\n{old[:200]}"
    base = " " * (len(old.split("\n")[0]) - len(old.split("\n")[0].lstrip()))
    out = []
    for ln in new.split("\n"):
        k = len(ln) - len(ln.lstrip("@"))
        out.append(base + "    " * (k - 1) + ln[k:].lstrip() if k else ln)
    s = s.replace(old, "\n".join(out), 1)


# 1. Artifact/config loads
rep(oblock(49), '@REC = _json.loads((LOGS / "final_reconciliation.json").read_text())\n'
    '@EXT, EXTP = REC["external"], REC["external_paired"]\n'
    '@VIT_CFG = _json.loads((ROOT / "configs/vit.json").read_text())\n'
    '@DM_CFG = _json.loads((ROOT / "configs/dmahr.json").read_text())\n'
    '@SMP_CFG = _json.loads((ROOT / "configs/sampling.json").read_text())\n'
    '@AUDIT = json.loads((LOGS / "data_audit.json").read_text())')

# 2. Layout helpers
rep(oblock(59), '@FIG = 0\n@COL_W = 3.25  # widened when the back matter switches to one column')
rep(oblock(123, 124), '@t = doc.add_table(rows=1, cols=len(headers))\n'
    '@for row in t.rows:\n'
    '@@row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))\n'
    '@t.alignment = WD_TABLE_ALIGNMENT.CENTER')
rep(oblock(134, 135), '@p.alignment = WD_ALIGN_PARAGRAPH.CENTER\n'
    '@p.paragraph_format.keep_with_next = True\n'
    '@set_font(p.add_run(str(h)), 8, True)')
rep(oblock(143), '@avail = COL_W')
rep(oblock(166), '@def figure(doc, path: Path, caption: str, width=None):')
rep(oblock(171, 172), '@FIG += 1\n@width = width or COL_W\n@p = doc.add_paragraph()')

# 3. Verified reference DOIs
for line, doi in ((212, "10.3322/caac.21834"), (215, "10.1016/S1470-2045(02)00679-4"),
                  (217, "10.1038/nature21056"), (220, "10.1016/j.bspc.2011.01.003"),
                  (225, "10.3390/cancers16172947"), (231, "10.1038/sdata.2018.161")):
    old = oblock(line)
    assert old.endswith('",')
    rep(old, '@' + old[:-2] + f' doi:{doi}.",')

# 4. Abstract
rep(oblock(289), '@        "primary Grad-CAM near the random-patch baseline (about 0.19-0.20). The published 41.04 dB figure was "')
rep(oblock(292, 294), '@        "that our adapter does not reproduce. "\n'
    '@        "A validation-only decision rule returned STOP because gate (b) failed on our own "\n'
    '@        "25k-55k lineage (three snapshots, mixed bf16/fp32); gates (c) and (d) were not run. "\n'
    '@        "No statistically significant improvement was established, which is not proof of no effect. "\n'
    '@        "H1 is benchmark-dependent, H2 is inconclusive and underpowered, and H3 is inconclusive."')

# 5. Introduction and related work
rep(oblock(313, 318), '@    para(doc, "Skin cancers, including melanoma and keratinocyte carcinoma, are common "\n'
    '@              "malignancies [1]-[3], while benign pigmented lesions are frequent in dermoscopic "\n'
    '@              "practice. Dermoscopy is the standard non-invasive examination [4], [5]. Automated "\n'
    '@              "classification from dermoscopic photographs reached dermatologist-level "\n'
    '@              "performance in a curated study [6]; the ISIC challenges provided large benchmark "\n'
    '@              "collections [7], [8]. Real images, however, contain artefacts absent from clean "\n'
    '@              "benchmarks. Hair is a pervasive artefact: it crosses lesions, occludes texture and "\n'
    '@              "can be mistaken for pigmented structures.")')
rep(oblock(319), '@    para(doc, "Hair-removal methods fall into two families. Classical methods such as DullRazor detect dark "')
rep(oblock(324, 325), '@              "questions: whether removing hair with such a model improves downstream "\n'
    '@              "classification, and whether the reported image-quality figure is reproducible.")')
rep(oblock(331, 333), '@    para(doc, "Prior evaluations rarely combine a frozen lesion-grouped split, matched "\n'
    '@              "input arms, a leakage-controlled training protocol, pre-registered "\n'
    '@              "statistics and an audit of the published checkpoint. This study "\n'
    '@              "combines these components. Its contributions are:")')
rep(oblock(363, 365), '@              "hair segmentation [11] and deep digital hair removal for segmentation [23]. A "\n'
    '@              "comparative methodological study of hair-repair methods on real hair reported "\n'
    '@              "blurred lesion detail and incomplete hair removal [9]; it did not evaluate "\n'
    '@              "downstream classification.")')

# 6. ViT method details
rep(oblock(418, 421), '@    para(doc, "The classifier was a torchvision ViT-B/16 with IMAGENET1K_V1 weights and a "\n'
    '@              "fixed seven-class head. The recipe came from configs/vit.json: " +\n'
    '@              str(VIT_CFG["image_size"]) + " px input, Adam with learning rate " +\n'
    '@              str(VIT_CFG["lr"]) + ", weight decay " + str(VIT_CFG["weight_decay"]) +\n'
    '@              ", cosine schedule with " + str(VIT_CFG["warmup_epochs"]) +\n'
    '@              " warm-up epochs, batch " + str(VIT_CFG["batch_size"]) + ", " +\n'
    '@              str(VIT_CFG["epochs"]) + " maximum epochs, early stopping after " +\n'
    '@              str(VIT_CFG["early_stopping_patience"]) + " epochs without validation " +\n'
    '@              VIT_CFG["early_stopping_metric"] + ", gradient clipping at " +\n'
    '@              str(VIT_CFG["grad_clip"]) + ", " + VIT_CFG["precision"] +\n'
    '@              " precision, cross-entropy without label smoothing and train-only "\n'
    '@              "inverse-frequency class weights. Training augmentation: "\n'
    '@              "RandomResizedCrop(scale " +\n'
    '@              str(VIT_CFG["augmentation"]["random_resized_crop_scale"]) + ", ratio " +\n'
    '@              str(VIT_CFG["augmentation"]["random_resized_crop_ratio"]) + "), "\n'
    '@              "horizontal/vertical flips at p=" +\n'
    '@              str(VIT_CFG["augmentation"]["horizontal_flip"]) + ", rotation " +\n'
    '@              str(VIT_CFG["augmentation"]["rotation_degrees"]) + " degrees and "\n'
    '@              "ColorJitter " + str(VIT_CFG["augmentation"]["color_jitter"]) +\n'
    '@              ". Evaluation resized the shorter side to " +\n'
    '@              str(int(VIT_CFG["image_size"] * 1.14)) +\n'
    '@              " px (bilinear) and centre-cropped to " + str(VIT_CFG["image_size"]) +\n'
    '@              " px, then applied ImageNet mean/std normalisation; lesion masks used "\n'
    '@              "nearest-neighbour resampling through the same geometry. Seeds were 42, "\n'
    '@              "123 and 2026, extended by 7, 11, 17, 23 and 31. Arms shared the "\n'
    '@              "manifest, recipe, seeds and evaluation code.")')

# 7. Diffusion details
rep(oblock(448, 452), '@    para(doc, "The repaired generator was trained for 50,000 iterations and fine-tuned for 20,000 "\n'
    '@              "iterations on real-strand composites whose targets and clean sources both came "\n'
    '@              "from train-split photographs. configs/dmahr.json fixes native and condition "\n'
    '@              "resolution at " + str(DM_CFG["native_resolution"]) + " px, " +\n'
    '@              str(DM_CFG["num_timesteps"]) + " linear-beta diffusion steps (" +\n'
    '@              str(DM_CFG["beta_schedule"]["linear_start"]) + " to " +\n'
    '@              str(DM_CFG["beta_schedule"]["linear_end"]) + "), U-Net dropout " +\n'
    '@              str(DM_CFG["unet"]["dropout"]) + ", optimizer " +\n'
    '@              DM_CFG["train"]["optimizer"] + " at learning rate " +\n'
    '@              str(DM_CFG["train"]["lr"]) + ", batch size " +\n'
    '@              str(DM_CFG["train"]["batch_size"]) + " and gradient clipping at 1.0; no EMA "\n'
    '@              "was used and checkpoints were written every " +\n'
    '@              str(DM_CFG["train"]["checkpoint_every"]) + " iterations. Sampling used "\n'
    '@              "respaced DDIM over the 2,000-step schedule, starting at t = 600 with 50 "\n'
    '@              "steps in FP32 and sampling batch " +\n'
    '@              str(DM_CFG["sampling"]["batch_size"]) + ". The released checkpoint was "\n'
    '@              "evaluated with the same sampler. "')

# 8. Detector counts and what was re-selected
rep(oblock(424), '@    d = PN["detector"]\n'
    '@    old = PN["old_detector"]\n'
    '@    dcnt = REC["detector"]')
rep(oblock(434, 444), '@              "The retuned detector\'s image sensitivity is 0.570, so it misses about 43% "\n'
    '@              "of labelled hair-positive images. This affects three things and only these: "\n'
    '@              "(i) Cv2 generator training targets were re-selected from the re-screened "\n'
    '@              "hair-present set; (ii) the hair-present classifier subsets were re-selected "\n'
    '@              "by the same flag; and (iii) preprocessing masks for Arm B and the DullRazor "\n'
    '@              "step were regenerated. Model weights, the lesion-group split and Arm A "\n'
    '@              "images were not re-selected. Recomputed from the frozen manifest, "\n'
    '@              "hair-present counts are train " + str(dcnt["train"]["present"]) + "/" +\n'
    '@              str(dcnt["train"]["n"]) + " (" + fnum(dcnt["train"]["pct"], 2) + "%), "\n'
    '@              "validation " + str(dcnt["val"]["present"]) + "/" + str(dcnt["val"]["n"]) +\n'
    '@              " (" + fnum(dcnt["val"]["pct"], 2) + "%), test " +\n'
    '@              str(dcnt["test"]["present"]) + "/" + str(dcnt["test"]["n"]) + " (" +\n'
    '@              fnum(dcnt["test"]["pct"], 2) + "%); overall " +\n'
    '@              str(dcnt["all"]["present"]) + "/" + str(dcnt["all"]["n"]) + " (" +\n'
    '@              fnum(dcnt["all"]["pct"], 2) + "%). Earlier summaries quoting 404/7011 "\n'
    '@              "(5.76%) used an unsynchronised count and are superseded. The earlier 6.2% "\n'
    '@              "versus 7.7% discrepancy came from the frozen detector\'s 1% coverage "\n'
    '@              "threshold versus the retuned 12% threshold; both are detector-defined, "\n'
    '@              "not ground-truth hair prevalence. The frozen configuration (SHA-256 "\n'
    '@              "9b2226e2...) re-screened the cohort to 622 hair-present and 9,393 "\n'
    '@              "hair-absent images and also drove Arm A* and the DullRazor step. "\n'
    '@              "Figure 1 shows the gate.")')

# 9. Image-quality and explainability methods
rep(oblock(468), '@    para(doc, "The 400 paired images came from 200 test-split photographs selected with seed "\n'
    '@              "20261117. Each was rendered once with the standard renderer (8-19 seeded "\n'
    '@              "dark or light curves, blur sigma 0.5-1.5, length 0.4-1.2 times the image "\n'
    '@              "dimension, image-ID hash plus seed 7000) and once with the hard renderer "\n'
    '@              "(18-33 straight curves of length 60-300 px, thickness 1-3 px, 22% light "\n'
    '@              "strands, seed from image ID and renderer name plus 70000). The unmodified "\n'
    '@              "raw photograph is the clean reference; no natural hairless pair exists. "\n'
    '@              "These test images were used only for this image-quality endpoint; no "\n'
    '@              "renderer, detector or generator was tuned on them. PSNR used data range " +\n'
    '@              str(SMP_CFG["psnr_data_range"]) + ", SSIM used data range " +\n'
    '@              str(SMP_CFG["ssim_data_range"]) + " with a " +\n'
    '@              str(SMP_CFG["ssim_win_size"]) + "x" + str(SMP_CFG["ssim_win_size"]) +\n'
    '@              " window, and LPIPS used the AlexNet backend (lpips 0.1.4). ")\n'
    '@    para(doc, "For explainability, primary Grad-CAM used the output of the last encoder "\n'
    '@              "block\'s ln_1, with the patch-embedding convolution as a labelled "\n'
    '@              "sensitivity target. The class token was dropped and the " +\n'
    '@              str(int(VIT_CFG["image_size"]) // 16) + "x" +\n'
    '@              str(int(VIT_CFG["image_size"]) // 16) + " patch tokens were reshaped to "\n'
    '@              "a 2-D grid; lesion masks passed through the same nearest-neighbour "\n'
    '@              "resize and centre crop as the classifier. Attention rollout multiplied "\n'
    '@              "identity-blended attention matrices with discard ratio 0.9. Lesion "\n'
    '@              "recall was the share of lesion pixels inside the top " +\n'
    '@              fnum(SMP_CFG["xai_top_fraction"], 1) + " of saliency pixels; pointing "\n'
    '@              "required the single most salient pixel to lie in the lesion (tolerance " +\n'
    '@              str(SMP_CFG["xai_pointing_tolerance_px"]) + " px). The shuffled-mask "\n'
    '@              "random-patch baseline and the fixed-centre Gaussian map are distinct "\n'
    '@              "controls, neither a learned chance level.")\n'
    '@    heading(doc, "F. Metrics and Statistical Protocol", 2)')

# 10. DERMAHAIR matched table and text
rep(oblock(516), '@            ["Our Cv2 arm (50k + 20k, respaced)",\n'
    '@             fnum(REC["dermahair_matched"]["cv2_psnr_matched"], 2),\n'
    '@             fnum(REC["dermahair_matched"]["cv2_ssim_matched"], 4),\n'
    '@             str(REC["dermahair_matched"]["cv2_n_matched"])],')
rep(oblock(518, 520), '@        ], caption="Exploratory image quality on the same 704 DERMAHAIR image IDs: "\n'
    '@                   "the released checkpoint, Cv2 (recomputed after excluding the three "\n'
    '@                   "pixel-identical pairs) and retuned DullRazor. The released checkpoint "\n'
    '@                   "leads here, so H1 is benchmark-dependent. Sources: dermahair_repro.json; "\n'
    '@                   "final_round/cv2_dermahair_matched704.csv; "\n'
    '@                   "final_round/dermahair_retuned_dullrazor_704.json.")')
rep(oblock(521, 522), '@        para(doc, "The three excluded pairs have pixel-identical hairy and clean references "\n'
    '@                   "(undefined PSNR); the same IDs were removed from all three rows. On "\n'
    '@                   "the matched set Cv2 is " +\n'
    '@                   fnum(-REC["dermahair_matched"]["psnr_delta_cv2_minus_released"], 2) +\n'
    '@                   " dB below the released checkpoint. Retuned DullRazor (" +\n'
    '@                   fnum(DR["psnr_up"], 2) + " dB) remains far below it. "')

# 11. Explainability results wording
rep(oblock(611, 614), '@    para(doc, "The random-patch baseline (about 0.19-0.20) is a shuffled-mask reference; "\n'
    '@              "the fixed-centre Gaussian control is a centre-biased geometric map. "\n'
    '@              "Neither is a learned chance level. Primary Grad-CAM recall is near the "\n'
    '@              "random-patch baseline for most arms (Cv2 is slightly above it), and all "\n'
    '@              "between-arm recall comparisons were struck by the seed-spread rule, so "\n'
    '@              "H3 is inconclusive.")')
rep(oblock(629, 630), '@                  + "). These findings do not establish that every edge or corner "\n'
    '@                  "activation is harmless; they show that outer-token norms and input "\n'
    '@                  "ablations do not support a simple centre-bias explanation alone.")')

# 12. Table X stop reason
rep(oblock(665), '@         "50k base + 20k fine-tune; STOP because pre-registered gate (b) failed on our own "\n'
    '@         "25k-55k lineage; gates (c),(d) not run"],')

# 13. Discussion verdicts and training-stop explanation
rep(oblock(677, 685), '@    para(doc, "H1 is mixed and benchmark-dependent: the classical arm was better on both "\n'
    '@              "project synthetic geometry policies, whereas on the public DERMAHAIR "\n'
    '@              "pairs the released diffusion checkpoint reached " +\n'
    '@              fnum(REC["dermahair_matched"]["released_psnr"], 2) + " dB against " +\n'
    '@              fnum(DR["psnr_up"], 2) + " dB for retuned DullRazor and " +\n'
    '@              fnum(REC["dermahair_matched"]["cv2_psnr_matched"], 2) +\n'
    '@              " dB for our Cv2 arm. H2 is inconclusive and underpowered: point "\n'
    '@              "estimates favour original images, no comparison survived Holm "\n'
    '@              "correction, and the study is not sized to resolve differences of this "\n'
    '@              "magnitude; this is not proof of no effect. H3 is inconclusive because "\n'
    '@              "primary Grad-CAM recall was near the random-patch baseline and all "\n'
    '@              "between-arm rows were struck by the seed-spread rule.")')
rep(oblock(703, 704), '@               "iteration-curve evidence. Stopping followed the pre-registered rule, "\n'
    '@               "not a claim that longer training was proven worse. Reporting a null "\n'
    '@               "result honestly is a valid outcome.")')

# 14. Conclusion
rep(oblock(721, 729), '@    para(doc, "This study asked whether diffusion hair removal improves dermoscopic "\n'
    '@              "image quality and classification under a controlled protocol, and "\n'
    '@              "whether a published image-quality figure could be reproduced. The "\n'
    '@              "classical baseline was stronger on the project\'s paired image quality, "\n'
    '@              "the released diffusion checkpoint was stronger on DERMAHAIR, no cleaned "\n'
    '@              "arm established a classification improvement and the published figure "\n'
    '@              "was not reproduced. H1 is benchmark-dependent, H2 remains inconclusive "\n'
    '@              "and underpowered, and H3 remains inconclusive. The released checkpoint "\n'
    '@              "is out-of-distribution relative to our lineage, so the long-horizon "\n'
    '@              "comparison is contextual. Absence of a significant improvement is not "\n'
    '@              "proof that hair removal cannot help. The work contributes a frozen and "\n'
    '@              "audited split, an independently retuned detector, a matched multi-arm "\n'
    '@              "evaluation, a pre-registered statistical protocol and a transparent "\n'
    '@              "cost-controlled decision to stop.")')

# 15. Single-column back matter
rep(oblock(239), '@def build():\n@@global COL_W')
rep(oblock(735), '@    back = doc.add_section(WD_SECTION.CONTINUOUS)\n'
    '@    back.page_width = Inches(8.27)\n'
    '@    back.page_height = Inches(11.69)\n'
    '@    back.top_margin = Inches(0.75)\n'
    '@    back.bottom_margin = Inches(1.69)\n'
    '@    back.left_margin = Inches(0.564)\n'
    '@    back.right_margin = Inches(0.564)\n'
    '@    set_columns(back, 1)\n'
    '@    COL_W = 6.95\n'
    '@    # VIII. REFERENCES')

# 16. Eight-seed A* table
rep(oblock(764), '@    arows = []\n'
    '@    for q in REC["astar_8seed"]:\n'
    '@@    arows.append([q["subset"], q["comparison"], "{:+.3f}".format(q["difference"]),\n'
    '@@                  "[{:+.3f}, {:+.3f}]".format(q["ci_low"], q["ci_high"]),\n'
    '@@                  fnum(q["p_raw"], 3), fnum(q["p_holm"], 3)])\n'
    '@    table(doc, ["Subset", "Comparison", "Diff.", "95% CI", "p raw", "Holm p"], arows,\n'
    '@          caption="Eight-seed 128 px geometry controls. Source: "\n'
    '@                  "phase6_statistical_comparisons_v2_8seed.csv.")\n'
    '@    rows8 = []')

# 17. Cost rows
rep(oblock(795), '@        ["Verification and final round", "$0.10 + $1.39 estimated", "A100 wall clock; 5 USD soft cap"],\n'
    '@        ["A100-80GB, all logged jobs",\n'
    '@         fnum(REC["gpu_hours"]["A100-80GB"], 2) + " GPU-h",\n'
    '@         "estimated $" + fnum(REC["gpu_cost_usd_estimated"]["A100-80GB"], 2) +\n'
    '@         " at $0.000694/s"],\n'
    '@        ["A100-40GB, all logged jobs",\n'
    '@         fnum(REC["gpu_hours"]["A100-40GB"], 2) + " GPU-h",\n'
    '@         "estimated $" + fnum(REC["gpu_cost_usd_estimated"]["A100-40GB"], 2) +\n'
    '@         " at $0.000583/s"],\n'
    '@        ["GPU type recorded only as cuda",\n'
    '@         fnum(REC["gpu_hours"]["unspecified_cuda"], 2) + " GPU-h",\n'
    '@         "NOT PRICED: hardware type unavailable"],\n'
    '@    ], caption="Cost control summary. GPU hours are summed over all " +\n'
    '@               str(REC["run_registry_n"]) + " entries in run_registry.jsonl; prices "\n'
    '@               "were read from the provider page on 11 November 2026. Entries whose "\n'
    '@               "GPU type is only \'cuda\' are not priced; no invoice-level cost is "\n'
    '@               "claimed.")')

# 18. Appendix F clarifications
rep(oblock(830), '@        ], caption="Frozen paste-back setting chosen on validation only; test not used for "\n'
    '@                   "the choice. The 99.62% preserved-pixel value is the complement of "\n'
    '@                   "the 0.38% masked region, not an independent image-quality metric.")')
rep(oblock(842, 844), '@            table(doc, ["Arm", "Raw drop", "Area-normalised", "95% CI", "Mask area", "Seeds"], rows,\n'
    '@                  caption="Lesion-masking confidence drop on 200 test images (3 seeds). "\n'
    '@                          "Area-normalised = raw drop / frozen lesion area in the model "\n'
    '@                          "frame. Source: final_round/lesion_mask_norm.json and "\n'
    '@                          "final_round/w5_summary_test.json.")')
rep(oblock(845, 848), '@            para(doc, "The mask-restricted fill preserves almost all original pixels, and the "\n'
    '@                      "classical arm shows the largest lesion-masking confidence drop. "\n'
    '@                      "These are measured fidelity and sensitivity findings, not evidence "\n'
    '@                      "of improved classification. An earlier full-resolution paste-back "\n'
    '@                      "of the diffusion fill failed its pre-registered validation gates "\n'
    '@                      "(decision D36: coarse 31.76 dB / 0.831 SSIM failed D1 and D2; "\n'
    '@                      "thin 33.33 dB / 0.846 passed D1 but failed D2 at the 0.90 bar). "\n'
    '@                      "No Cv2p test images were built and no ViT was trained. The masked "\n'
    '@                      "check above is a separate validation-only fidelity test, not a "\n'
    '@                      "rescue of that variant.", size=9)')

# 19. Appendix G: external real-hair validation
rep(oblock(852), '@    heading(doc, "APPENDIX G. EXPLORATORY EXTERNAL REAL-HAIR VALIDATION")\n'
    '@    para(doc, "This is a separate experiment with a separate detector configuration and a "\n'
    '@              "separate Mendeley image set; it is not part of the HAM10000 confirmatory "\n'
    '@              "experiment. The primary inference run requested 395 images. No paired "\n'
    '@              "natural hairless references exist, lesion preservation is NOT VERIFIED "\n'
    '@              "(no lesion masks), and no blinded human ratings are available. All values "\n'
    '@              "below are proxy change measurements, not evidence of image-quality or "\n'
    '@              "clinical superiority.")\n'
    '@    erows = []\n'
    '@    for name, label in (("dm_ahr_base", "Base DM-AHR"),\n'
    '@@                        ("dm_ahr_finetuned", "Fine-tuned DM-AHR"),\n'
    '@@                        ("dullrazor", "DullRazor")):\n'
    '@@        q = EXT[name]\n'
    '@@        erows.append([label, str(int(q["n"])), fnum(q["hair_changed_mean"], 3),\n'
    '@@                      fnum(q["nonhair_changed_mean"], 3), fnum(q["residual_proxy_mean"], 3)])\n'
    '@    table(doc, ["Method", "n", "Hair-region changed", "Non-hair changed",\n'
    '@                "Residual-hair proxy"], erows,\n'
    '@          caption="Exploratory real-hair proxy means. Source: "\n'
    '@                  "reports/real_hair_validation/method_summary.csv.")\n'
    '@    prows = []\n'
    '@    for key, label in (("hair_region_changed", "Hair-region change"),\n'
    '@@                       ("nonhair_region_changed", "Non-hair change"),\n'
    '@@                       ("residual_hair_proxy", "Residual-hair proxy")):\n'
    '@@        q = EXTP[key]\n'
    '@@        prows.append([label, "{:+.4f}".format(q["difference_finetuned_minus_base"]),\n'
    '@@                      "[{:+.4f}, {:+.4f}]".format(q["ci_low"], q["ci_high"]),\n'
    '@@                      fnum(q["bootstrap_p_holm"], 3)])\n'
    '@    table(doc, ["Paired endpoint", "Fine-tuned minus base", "95% CI", "Holm p"], prows,\n'
    '@          caption="Paired image-level bootstrap, 5,000 replicates, seed 20261117; "\n'
    '@                  "fine-tuned minus base generator. Source: "\n'
    '@                  "base_vs_finetuned_comparison.csv.")\n'
    '@    para(doc, "Fine-tuning reduced the residual-hair proxy by " +\n'
    '@              fnum(abs(EXTP["residual_hair_proxy"]["difference_finetuned_minus_base"]), 4) +\n'
    '@              " but increased non-hair change by " +\n'
    '@              fnum(EXTP["nonhair_region_changed"]["difference_finetuned_minus_base"], 4) +\n'
    '@              ". Change is not correctness: without a natural hairless pair, neither "\n'
    '@              "value is an image-quality improvement. The residual-hair proxy uses the "\n'
    '@              "same detector whose real-hair specificity is poor, so these estimates "\n'
    '@              "are exploratory.")\n'
    '@\n'
    '@OUT.parent.mkdir(parents=True, exist_ok=True)')

# 20. Figure captions/sizes
rep(oblock(812), '@           "Retuned-DullRazor on 20 distinct validation images (top: before; bottom: "\n'
    '@           "after). "')
rep(oblock(816, 818), '@    figure(doc, ROOT / "reports/real_hair_validation/mendeley_contact_sheet.png",\n'
    '@           "Agent-reviewed detector overlay on four distinct Mendeley images (12 "\n'
    '@           "panels: original | hair mask | overlay per image). Legend: white lines "\n'
    '@           "are detector hair masks; overlays blend the mask into the original. No "\n'
    '@           "paired hairless reference exists. Source: external validation sheet.", width=6.6)')
rep(oblock(850), '@                   "Seed-level mean Grad-CAM and rollout maps by arm on the test subset.", width=5.2)')

target.write_text(s, encoding="utf-8")
print("patched", len(s))
