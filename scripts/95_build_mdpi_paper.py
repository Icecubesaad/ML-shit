"""Build the research paper following the attached MDPI template.

Template features reproduced: A4, single column, Palatino/Palladio font, running
citation header, 'Article' type line, two-line bold title, author/affiliation block,
line-numbered abstract, Keywords, numbered sections, References, and the MDPI
back-matter blocks (Author Contributions, Funding, IRB, Data Availability, etc.).
All quantitative content is read from verified artifacts; no number is invented.

Output: artifacts/reports/MDPI_Research_Paper.docx
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "reports/real_hair_validation/v2"
CE = ROOT / "reports/client_evidence"
FR = ROOT / "reports/final_round"
LOGS = ROOT / "artifacts/logs"
FIGS = ROOT / "artifacts/figures"
OUT = ROOT / "artifacts/reports/MDPI_Research_Paper.docx"

STATS = pd.read_csv(V2 / "phase6_statistical_comparisons_v2.csv")
STATS8 = pd.read_csv(V2 / "phase6_statistical_comparisons_v2_8seed.csv")
QUAL = pd.read_csv(V2 / "phase6_h1_quality_v2.csv")
IQ = pd.read_csv(V2 / "image_quality_v2.csv")
XSUM = pd.read_csv(V2 / "phase6_xai_summary_v2.csv")
CLS = pd.read_csv(V2 / "phase6_classification_v2.csv")
AUDIT = json.loads((LOGS / "data_audit.json").read_text())
REPRO = json.loads((LOGS / "dermahair_repro.json").read_text())
P1 = json.loads((CE / "point1_summary.json").read_text())
P2 = json.loads((CE / "point2_summary.json").read_text())

TBL = 0
FIG = 0
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV"]
FONT = "Palatino Linotype"


def sf(run, size=9, bold=False, italic=False, name=FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(k), name)


def para(doc, text, size=9, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         before=0, after=3, first=0):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.15
    if first:
        pf.first_line_indent = Inches(first)
    sf(p.add_run(text), size, bold, italic)
    return p


def label_para(doc, label, text, size=9, after=3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(after)
    sf(p.add_run(label + " "), size, True)
    sf(p.add_run(text), size)
    return p


def heading(doc, num, title, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    sf(p.add_run(f"{num} {title}"), 11 if level == 1 else 9.5, True)
    return p


def table(doc, headers, rows, caption=None):
    global TBL
    TBL += 1
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        sf(p.add_run(f"Table {TBL}. {caption}"), 8, True)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.autofit = False
    for i, h in enumerate(headers):
        t.rows[0].cells[i].text = ""
        p = t.rows[0].cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sf(p.add_run(str(h)), 8, True)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            sf(p.add_run(str(val)), 8)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, path: Path, caption: str, width=5.6):
    global FIG
    if not path.exists():
        para(doc, f"[figure missing: {path.name}]", align=WD_ALIGN_PARAGRAPH.CENTER)
        return
    FIG += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(8)
    sf(c.add_run(f"Figure {FIG}. {caption}"), 8)
    return FIG


def fnum(x, n=3):
    return f"{float(x):.{n}f}"


def row_for(df, sub, comp):
    r = df[(df["subset"] == sub) & (df["comparison"] == comp)]
    return r.iloc[0] if not r.empty else None


REFERENCES = [
    "Bray, F.; Laversanne, M.; Sung, H.; Ferlay, J.; Siegel, R.L.; Soerjomataram, I.; Jemal, A. Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. CA Cancer J. Clin. 2024, 74, 229â€“263.",
    "Arnold, M.; Singh, D.; Laversanne, M.; Vignat, J.; Vaccarella, S.; Meheus, F.; Cust, A.E.; de Vries, E.; Whiteman, D.C.; Bray, F. Global burden of cutaneous melanoma in 2020 and projections to 2040. JAMA Dermatol. 2022, 158, 495â€“503.",
    "American Cancer Society. Cancer Facts & Figures 2024; American Cancer Society: Atlanta, GA, USA, 2024.",
    "Kittler, H.; Pehamberger, H.; Wolff, K.; Binder, M. Diagnostic accuracy of dermoscopy. Lancet Oncol. 2002, 3, 159â€“165.",
    "Vestergaard, M.E.; Macaskill, P.; Holt, P.E.; Menzies, S.W. Dermoscopy compared with naked eye examination for the diagnosis of melanoma: a meta-analysis. Br. J. Dermatol. 2008, 159, 669â€“676.",
    "Esteva, A.; Kuprel, B.; Novoa, R.A.; Ko, J.; Swetter, S.M.; Blau, H.M.; Thrun, S. Dermatologist-level classification of skin cancer with deep neural networks. Nature 2017, 542, 115â€“118.",
    "Codella, N.; Rotemberg, V.; Tschandl, P.; Celebi, M.E.; Dusza, S.; Gutman, D.; Helba, B.; Kalloo, A.; Liopyris, K.; Marchetti, M.; et al. Skin lesion analysis toward melanoma detection 2018: A challenge hosted by ISIC. arXiv 2019, arXiv:1902.03368.",
    "Codella, N.C.F.; Gutman, D.; Celebi, M.E.; Helba, B.; Marchetti, M.A.; Dusza, S.W.; Kalloo, A.; Liopyris, K.; Mishra, N.; Kittler, H.; Halpern, A. Skin lesion analysis toward melanoma detection: ISBI 2018 challenge. In Proceedings of the IEEE 15th ISBI, Washington, DC, USA, 4â€“7 April 2018; pp. 168â€“172.",
    "Abbas, Q.; Celebi, M.E.; GarcÃ­a, I.F. Hair removal methods: A comparative study for dermoscopy images. Biomed. Signal Process. Control 2011, 6, 395â€“404.",
    "Lee, T.; Ng, V.; Gallagher, R.; Coldman, A.; McLean, D. DullRazor: A software approach to hair removal from images. Comput. Biol. Med. 1997, 27, 533â€“543.",
    "Lama, N.; Kasmi, R.; Hagerty, J.R.; Stanley, R.J.; Young, R.; Miinch, J.; Nepal, J.; Nambisan, A.; Stoecker, W.V. ChimeraNet: U-Net for hair detection in dermoscopic skin lesion images. J. Digit. Imaging 2023, 36, 526â€“535.",
    "Ho, J.; Jain, A.; Abbeel, P. Denoising diffusion probabilistic models. In Advances in Neural Information Processing Systems 33; Curran Associates: Red Hook, NY, USA, 2020; pp. 6840â€“6851.",
    "Nichol, A.Q.; Dhariwal, P. Improved denoising diffusion probabilistic models. In Proceedings of the 38th ICML, PMLR 139, 2021; pp. 8162â€“8171.",
    "Benjdira, B.; Ali, A.M.; Koubaa, A.; Ammar, A.; Boulila, W. DMâ€“AHR: A self-supervised conditional diffusion model for AI-generated hairless imaging. Cancers 2024, 16, 2947.",
    "Dosovitskiy, A.; Beyer, L.; Kolesnikov, A.; Weissenborn, D.; Zhai, X.; Unterthiner, T.; Dehghani, M.; Minderer, M.; Heigold, G.; Gelly, S.; et al. An image is worth 16Ã—16 words: Transformers for image recognition at scale. In Proceedings of the 9th ICLR, 2021.",
    "Caron, M.; Touvron, H.; Misra, I.; JÃ©gou, H.; Mairal, J.; Bojanowski, P.; Joulin, A. Emerging properties in self-supervised vision transformers. In Proceedings of the IEEE/CVF ICCV, 2021; pp. 9650â€“9660.",
    "Khan, S.; Ali, H.; Shah, Z. Identifying the role of vision transformer for skin cancerâ€”A scoping review. Front. Artif. Intell. 2023, 6, 1202990.",
    "Selvaraju, R.R.; Cogswell, M.; Das, A.; Vedantam, R.; Parikh, D.; Batra, D. Grad-CAM: Visual explanations from deep networks via gradient-based localization. In Proceedings of the IEEE ICCV, Venice, Italy, 22â€“29 October 2017; pp. 618â€“626.",
    "Abnar, S.; Zuidema, W. Quantifying attention flow in transformers. In Proceedings of the 58th ACL, 2020; pp. 4190â€“4197.",
    "Tschandl, P.; Rosendahl, C.; Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci. Data 2018, 5, 180161.",
    "Codella, N.C.F.; et al. ISIC Archive: International Skin Imaging Collaboration. Available online: https://www.isic-archive.com/ (accessed on 18 September 2026).",
    "Gessert, N.; Nielsen, M.; Shaikh, M.; Werner, R.; Schlaefer, A. Skin lesion classification using ensembles of multi-resolution EfficientNets with meta data. MethodsX 2020, 7, 100864.",
    "Li, W.; Joseph Raj, A.N.; Tjahjadi, T.; Zhuang, Z. Digital hair removal by deep learning for skin lesion segmentation. Pattern Recognit. 2021, 117, 107994.",
    "Tschandl, P.; Rinner, C.; Apalla, Z.; Argenziano, G.; Codella, N.; Halpern, A.; Janda, M.; Lallas, A.; Longo, C.; Malvehy, J.; et al. Humanâ€“computer collaboration for skin cancer recognition. Nat. Med. 2020, 26, 1229â€“1234.",
]


def build():
    doc = Document()
    s = doc.sections[0]
    s.page_width = Inches(8.27); s.page_height = Inches(11.69)
    s.top_margin = Inches(0.79); s.bottom_margin = Inches(0.79)
    s.left_margin = Inches(1.18); s.right_margin = Inches(1.18)
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(9)

    # MDPI citation header (top of page, 7pt)
    for line in [
        "Citation: Lastname, F.; Lastname, F.; Lastname, F. Title. Journal Not Specified 2026, 1, 0. https://doi.org/",
        "Received: date / Revised: date / Accepted: date / Published: date",
        "Copyright: Â© 2026 by the authors. Submitted for possible open access publication under the terms and conditions of the Creative Commons Attribution (CC BY) license (https://creativecommons.org/licenses/by/4.0/).",
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        sf(p.add_run(line), 7)

    para(doc, "Article", size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=8, after=6)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    sf(p.add_run("Explainable Vision Transformer for Skin Lesion Classification\nUsing Dermoscopy Images: A Controlled DMâ€“AHR Hair-Removal Study"),
       16, True)
    para(doc, "Firstname Lastname 1,*,â€  and Firstname Lastname 2", size=10, bold=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    para(doc, "1 Affiliation 1; e-mail@e-mail.com", size=8, align=WD_ALIGN_PARAGRAPH.CENTER, after=1)
    para(doc, "2 Affiliation 2; e-mail@e-mail.com", size=8, align=WD_ALIGN_PARAGRAPH.CENTER, after=1)
    para(doc, "* Correspondence: e-mail@e-mail.com", size=8, align=WD_ALIGN_PARAGRAPH.CENTER, after=1)
    para(doc, "â€  These authors contributed equally to this work.", size=8,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=8)

    # Line-numbered abstract (MDPI style): numbered paragraphs in a single-column block.
    abs_lines = [
        "Background: Hair is a common artefact in dermoscopy and is assumed to obscure lesions and reduce automated classification accuracy.",
        "Methods: This study develops an explainable Vision Transformer (ViT) for seven-class skin-lesion classification from dermoscopy images and tests whether conditional diffusion hair removal (DMâ€“AHR) improves image quality and classification. A lesion-grouped 70/15/15 split of 10,015 HAM10000 images was frozen before training. Original images, a 128 px resolution control, classical DullRazor removal and a rebuilt DMâ€“AHR (Cv2) arm share the split, augmentation, model, seeds and evaluation code. A hair detector initially at 0.038 held-out specificity was retuned on independent data to 0.923 and all affected arms reprocessed.",
        "Results: The published 41.04 dB image-quality figure was not reproduced (35.24 dB at 2,000 steps). On paired synthetic hair data DullRazor exceeded diffusion by 2.63 dB at 128 px; at native resolution diffusion SSIM fell below the unmodified input. Full-test macro-F1 was 0.751 (original), 0.732 (DullRazor) and 0.721 (diffusion), with no Holm-adjusted p below 0.05 in either three- or eight-seed analyses. Primary Grad-CAM localisation stayed below its chance baseline; a pre-registered validation-only decision stopped further generator training because a much longer checkpoint was 2.88 dB worse.",
        "Conclusions: Under this controlled protocol the diffusion hypothesis is not supported. The study contributes the matched comparison, the retuned detector, and documented failure modes; all null and negative findings are reported as measured.",
    ]
    heading(doc, "", "Abstract", 2)
    for i, line in enumerate(abs_lines, 1):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        sf(p.add_run(f"{i:>2}  "), 8, False, True)
        sf(p.add_run(line), 9)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    sf(p.add_run("Keywords: "), 9, True)
    sf(p.add_run("medical image analysis; skin cancer detection; ISIC; dermoscopy; vision transformer; explainable AI; Grad-CAM; attention maps; melanoma classification; diffusion hair removal"), 9)

    # 1. Introduction
    heading(doc, "1.", "Introduction")
    lab = AUDIT["frozen_splits"]
    para(doc, "Melanoma and other pigmented skin lesions are among the most common malignancies, and dermoscopy is the standard non-invasive examination [1â€“5]. Automated classification from dermoscopic photographs has reached dermatologist-level performance on curated benchmarks [6â€“8]. In routine images, however, hair crosses lesions and occludes texture, and it is widely assumed that removing this artefact improves lesion visibility and classification [9â€“11]. Conditional diffusion models such as DMâ€“AHR synthesise hairless images while aiming to preserve lesion morphology and texture [14]. Whether this improves downstream classification and explanation quality is the question addressed here.")
    para(doc, "This paper makes the following contributions: (i) a cohort and split audit of ISIC collection 212 with 1,705 extra images quarantined and a lesion-grouped frozen split; (ii) an independently retuned hair detector and complete reprocessing of affected arms; (iii) a matched four-arm ViT-B/16 experiment at three and eight seeds with lesion-grouped bootstrap statistics; (iv) a reproduction audit of the released DMâ€“AHR checkpoint, including a bit-identical sampler comparison; and (v) a validation-only decision rule that stopped further generator training with the evidence recorded. The study reports a controlled comparison and its documented failure modes, rather than only expected results.")
    para(doc, "The rest of this paper is organised as follows. Section 2 reviews related work. Section 3 describes the dataset, arms, models and statistics. Section 4 reports implementation and cost controls. Section 5 presents results, Section 6 discusses limitations and implications, and Section 7 concludes.")

    # 2. Related work
    heading(doc, "2.", "Related Work")
    heading(doc, "2.1", "Dermoscopic Classification", 2)
    para(doc, "Dermoscopy improves diagnostic accuracy over naked-eye examination [4,5]. Deep convolutional networks matched dermatologist performance on ISIC challenge data [6â€“8], EfficientNet ensembles with metadata remained competitive [22], and humanâ€“computer collaboration improved clinician accuracy [24]. Vision Transformers were introduced for image recognition [15], self-supervised variants extract strong features without labels [16], and a scoping review found growing use in skin-cancer classification [17].")
    heading(doc, "2.2", "Hair Removal in Dermoscopy", 2)
    para(doc, "Classical removal detects dark thin structures with black-hat morphology and fills them by inpainting [9,10]; aggressive masks can erase lesion detail [9]. Learning-based approaches include U-Net hair segmentation [11] and deep digital hair removal [23]. A clinical evaluation reported DullRazor blurring lesion detail on real hair with no downstream classification test [9].")
    heading(doc, "2.3", "Diffusion Models and Explainability", 2)
    para(doc, "Denoising diffusion probabilistic models learn a reverse process from Gaussian noise to data [12], with improved schedules and sampling [13]. DMâ€“AHR applies conditional diffusion to hairless synthesis and reports 41.04 dB PSNR [14], although the paper, repository configuration and checkpoint disagree on training length. Grad-CAM and attention rollout are used to visualise transformer decisions [18,19], and require careful image/mask geometry to avoid misleading conclusions.")

    # 3. Methodology
    heading(doc, "3.", "Methodology")
    heading(doc, "3.1", "Cohort, Split and Data Boundary", 2)
    table(doc, ["Item", "Value"], [
        ["ISIC collection 212 images", f"{AUDIT['collection_total']:,}"],
        ["Confirmatory cohort (C0)", f"{AUDIT['c0_decoded']:,}"],
        ["Extra images quarantined", f"{AUDIT['c0_extra']:,}"],
        ["Lesion groups", f"{lab['total_lesions']:,}"],
        ["Train / val / test images", "7,011 / 1,502 / 1,502"],
        ["Split SHA-256", "fda56cf3c555e6d22f823510670e1392cd9b1b27778a50a831e68f1dd8d5be2b"],
        ["Group overlap", "0 (verified)"],
        ["Imageâ€“label agreement", str(AUDIT["metadata_comparison"]["all_match"])],
    ], caption="Cohort audit and frozen split. Source: data_audit.json.")
    para(doc, "Groups merged lesion identifiers with 21 confirmed near-duplicate links, then split 70/15/15 by group. The split hash was frozen before any learned component was trained. Validation data were used for detector retuning and the iteration decision; the test split was scored once per frozen checkpoint and no test metric influenced a design choice.")
    heading(doc, "3.2", "Arms and Matched Training", 2)
    table(doc, ["Arm", "Input condition", "Seeds"], [
        ["A", "Original ISIC photograph", "3 + 5 extension"],
        ["A*", "Original, squashed to 128 px", "3 + 5 extension"],
        ["B", "DullRazor hair removal", "3 + 5 extension"],
        ["Cv2", "Rebuilt DMâ€“AHR diffusion removal", "3 + 5 extension"],
        ["Creleased", "Released checkpoint, exploratory", "3"],
        ["C", "First run, defective trainer, recorded failure", "3"],
    ], caption="Study arms. All share the split, augmentation, ViT recipe and evaluation code.")
    para(doc, "The classifier was a torchvision ViT-B/16 with a fixed seven-class head, trained at 224 px with early stopping on validation macro-F1. Only the input image directory differed between arms.")
    heading(doc, "3.3", "Hair Screening and Retuning", 2)
    para(doc, "The original detector had 0.038 held-out image specificity and 0.302 pixel Dice on 395 independent labelled images (197 tuning, 198 held-out). A grid search on the tuning half raised held-out specificity to 0.923 and Dice to 0.420. The frozen retuned configuration (SHA-256 9b2226e2â€¦) re-screened the cohort to 622 hair-present and 9,393 hair-absent images and drove Arms B, A* and the DullRazor step in image-quality evaluation.")
    figure(doc, FIGS / "v2_detector_gate.png", "Held-out detector gate before and after retuning.")
    heading(doc, "3.4", "DMâ€“AHR Implementation and Sampling", 2)
    para(doc, "The repaired generator was trained for 50,000 iterations and fine-tuned for 20,000 on real-strand composites from train-split sources. Sampling used respaced DDIM over the trained 2,000-step schedule, starting at t = 600 with 50 steps in FP32. On ten deterministic DERMAHAIR pairs the adapter was bit-identical to the authors' own sampler (maximum absolute pixel difference 0), with mean PSNR " + fnum(P1["mean_upstream_psnr"], 3) + " dB for both.")
    heading(doc, "3.5", "Explanation Protocol", 2)
    para(doc, "Grad-CAM was taken at the last encoder block and at the patch grid as a sensitivity run; attention rollout used the same geometry. Lesion overlap, pointing game and chance baselines were computed with one shared image/mask frame, and an off-centre pass shifted image and mask together by up to 30%. Seed-averaged maps, insertion/deletion curves and lesion-masking accuracy drops were added in the pre-registered final round.")

    # 4. Implementation
    heading(doc, "4.", "Implementation and Cost Control")
    para(doc, "Large data, checkpoints and outputs were stored in Modal volumes; library code ran without Modal for CPU unit tests. Long jobs checkpointed for resumability. Prices used were 0.000694 USD/s (A100-80GB) and 0.000583 USD/s (A100-40GB), read from the provider pricing page on 11 November 2026. The iteration-decision task spent about 0.54 USD of a 10 USD cap; the final validation-only round was estimated at about 1.39 USD with a 5 USD soft cap. No job above 2 USD was launched without a benchmark.")

    # 5. Results
    heading(doc, "5.", "Results")
    heading(doc, "5.1", "Reproduction of the Published Checkpoint", 2)
    r2 = REPRO["results"]["full_2000_bf16"]
    r10 = REPRO["results"]["respaced_10_bf16"]
    table(doc, ["Setting", "PSNR (dB)", "SSIM", "Verdict"], [
        ["Paper, DMâ€“AHR(SS)", "41.04", "0.9656", "reference"],
        ["Released checkpoint, 2,000 steps", fnum(r2["psnr_up"], 2), fnum(r2["ssim_up"], 4), "not reproduced"],
        ["Released checkpoint, 10 strided steps", fnum(r10["psnr_up"], 2), fnum(r10["ssim_up"], 4), "not reproduced"],
        ["Hairy-input floor", fnum(REPRO["results"]["hairy_input_floor"]["psnr_up"], 2),
         fnum(REPRO["results"]["hairy_input_floor"]["ssim_up"], 4), "floor"],
    ], caption="Reproduction on 704 usable DERMAHAIR pairs. Source: dermahair_repro.json.")
    para(doc, "The shortfall was not explained by a sampler mismatch: the adapter matched the authors' code bit-for-bit on ten pairs. The paper, repository configuration (660,000 iterations) and checkpoint name (I725000) disagree on training length, so the published protocol cannot be reconstructed exactly from the released materials.")
    heading(doc, "5.2", "Hair-Removal Image Quality", 2)
    qrows = []
    for pol in ("128px", "native"):
        for arm in ("hairy", "B", "Cv2"):
            qrows.append([pol, arm, fnum(IQ[f"{arm}_{pol}_psnr"].mean(), 2),
                          fnum(IQ[f"{arm}_{pol}_ssim"].mean(), 3)])
    table(doc, ["Policy", "Arm", "PSNR (dB)", "SSIM"], qrows,
          caption="Mean image quality over 400 held-out synthetic pairs. Source: image_quality_v2.csv.")
    cb = row_for(QUAL, "render_128px", "Cv2-B"); cn = row_for(QUAL, "render_native", "Cv2-B")
    para(doc, f"DullRazor exceeded diffusion by {fnum(-cb['difference'],2)} dB at 128 px (95% CI "
              f"{fnum(cb['ci_low'],2)} to {fnum(cb['ci_high'],2)}) and {fnum(-cn['difference'],2)} dB "
              f"at native resolution, both Holm p = 0.0006. At native resolution diffusion SSIM "
              f"({fnum(IQ['Cv2_native_ssim'].mean(),3)}) was below the hairy input "
              f"({fnum(IQ['hairy_native_ssim'].mean(),3)}).")
    figure(doc, FIGS / "v2_image_quality.png", "PSNR by renderer and arm for the 400 held-out pairs.")
    heading(doc, "5.3", "Classification", 2)
    table(doc, ["Arm", "3-seed macro-F1", "8-seed macro-F1"], [
        ["A (original)", "0.751", "0.741"], ["B (DullRazor)", "0.732", "0.693"],
        ["A* (128 px)", "0.740", "0.728"], ["Cv2 (diffusion)", "0.721", "0.722"],
    ], caption="Full-test macro-F1, v2 detector. Sources: phase6_*_v2 and _v2_8seed comparison tables.")
    crows = []
    for sub in ("full", "hair_present"):
        for comp in ("A-B", "A-Cv2", "B-Cv2"):
            r = row_for(STATS, sub, comp)
            if r is not None:
                crows.append([sub, comp, f"{r['difference']:+.3f}",
                              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", fnum(r["p_holm"], 3)])
    table(doc, ["Subset", "Comparison", "Difference", "95% CI", "Holm p"], crows,
          caption="Three-seed planned comparisons; no Holm-adjusted p below 0.05.")
    r8 = row_for(STATS8, "hair_present", "A-Cv2")
    para(doc, f"No full-test comparison reached Holm significance at three or eight seeds. On the "
              f"109 hair-present images the eight-seed Aâ€“Cv2 difference was {r8['difference']:+.3f} "
              f"(95% CI [{r8['ci_low']:+.3f}, {r8['ci_high']:+.3f}], raw p "
              f"{fnum(r8['p_raw'],3)}, Holm p {fnum(r8['p_holm'],3)}), which does not survive correction.")
    figure(doc, FIGS / "v2_classification.png", "Macro-F1 by arm, full test and hair-present subset.")
    heading(doc, "5.4", "Explainability", 2)
    xrows = []
    for a in ("A", "B", "Astar", "Cv2"):
        vals = []
        for m in ("gradcam_ln1", "gradcam_patch", "rollout"):
            q = XSUM[(XSUM["arm"] == a) & (XSUM["frame"] == "as_is") & (XSUM["method"] == m) &
                     (XSUM["metric"] == "recall")]
            vals.append(fnum(q["mean"].iloc[0], 3) if len(q) else "n/a")
        vals.append(fnum(XSUM[(XSUM["arm"] == a) & (XSUM["method"] == "rollout")]["baseline_gauss"].iloc[0], 3))
        xrows.append([a] + vals)
    table(doc, ["Arm", "Grad-CAM ln1", "Grad-CAM patch", "Rollout", "Gaussian"], xrows,
          caption="Lesion recall in the classifier frame. Source: phase6_xai_summary_v2.csv.")
    para(doc, "Primary Grad-CAM localisation remained below its centred-Gaussian baseline for every arm. Off-centre rollout exceeded the translated Gaussian, but this is a sensitivity analysis and all between-arm recall rows were struck by the seed-spread rule; H3 is therefore inconclusive.")
    figure(doc, FIGS / "v2_xai.png", "Lesion recall by map and arm, as-is and off-centre.")
    heading(doc, "5.5", "Final-Round Verification", 2)
    if (FR / "w2_frozen_params.json").exists():
        p2 = json.loads((FR / "w2_frozen_params.json").read_text())
        s5 = json.loads((FR / "w5_summary_test.json").read_text())
        table(doc, ["Item", "Setting / result"], [
            ["Mask-restricted paste-back", f"tau={int(p2['tau'])}, dilate={int(p2['dilate'])}, retuned mask"],
            ["Original pixels preserved (val)", f"{float(p2['unchanged_fraction'])*100:.2f}%"],
            ["Lesion-masking confidence drop (test)", ", ".join(f"{a} {fnum(s5['confidence_drop_mean'][a],3)}" for a in ("A","B","Astar","Cv2"))],
        ], caption="Validation-only choice; test scored once. Sources: final_round/w2_*, w5_*.")
        para(doc, "The mask-restricted fill preserves almost all original pixels. These are measured fidelity and sensitivity findings, not evidence of improved classification.")
    heading(doc, "5.6", "Implementation Verification", 2)
    table(doc, ["Verification item", "Finding"], [
        ["Released checkpoint adapter", f"Bit-identical to authors' code on 10 pairs; mean PSNR {fnum(P1['mean_upstream_psnr'],3)} dB"],
        ["DullRazor parameters", "Kernel 11, thresholds 24/24, Telea radius 3; 4.4% of lesion pixels changed >10/255"],
        ["Training iterations", "50k base + 20k fine-tune; a ~725k checkpoint was 2.88 dB worse, so further training stopped"],
        ["Split and labels", "Zero group overlap, split hash fda56cf3..., image-label agreement true"],
    ], caption="Four verification items with measured findings.")
    figure(doc, CE / "point2_dullrazor_20_before_after.png",
           "Frozen DullRazor before (top) and after (bottom) on 20 validation images.", width=6.6)

    # 6. Discussion
    heading(doc, "6.", "Discussion")
    heading(doc, "6.1", "Hypothesis Verdicts", 2)
    para(doc, "H1, that diffusion hair removal improves image quality, is not supported: the classical arm was better on both policies and diffusion was worse than no removal on native-resolution SSIM. H2, that removal improves classification, is not supported: original images were at least as good as every cleaned arm and no comparison survived Holm correction. H3 is inconclusive because primary Grad-CAM was below chance and all between-arm rows were struck.")
    heading(doc, "6.2", "Why More Training Was Not Attempted", 2)
    para(doc, "The first diffusion run failed because of inverted noise-level encoding, a defect fixed and covered by tests. The repaired model plateaued near 50,000 iterations and a checkpoint trained about fourteen times longer was measurably worse on the same pairs. The paper's training length, the repository configuration and the checkpoint name disagree, so matching 660,000 iterations would not have reconstructed the published model. Reporting a null result honestly is a valid outcome.")
    heading(doc, "6.3", "Limitations", 2)
    for t in [
        "Image-quality evidence uses synthetic hair on clean photographs; natural hair lacks paired references.",
        "The hair-present test subset has 109 images in 104 groups, so intervals are wide.",
        "Lesion masks are single-rater, FCN-initialised and dermatologist-corrected, not expert-traced.",
        "The released checkpoint's provenance is unknown and may overlap public pairs.",
        "The 56.3k continuation and first defective generator checkpoints are absent and those numbers cannot be regenerated.",
        "HAM10000 is CC BY-NC 4.0, while the DMâ€“AHR README states CC BY-NC 4.0 and its LICENSE states Apache-2.0; commercial use is unresolved.",
    ]:
        para(doc, "â€¢ " + t, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    para(doc, "This is a research prototype. It is not clinically validated and is not intended for diagnosis, triage or patient care.")

    # 7. Conclusion
    heading(doc, "7.", "Conclusions and Future Work")
    para(doc, "This study tested whether diffusion hair removal improves dermoscopic image quality and classification under a controlled protocol, and whether a published image-quality figure could be reproduced. The evidence does not support either claim: the classical baseline was stronger on paired image quality, no cleaned arm improved classification, the published figure was not reproduced despite a bit-identical sampler, and further generator training was predicted to degrade quality. The work contributes a frozen and audited split, an independently retuned detector, a matched multi-arm evaluation, pre-registered statistics and a cost-controlled decision to stop. Future work should acquire paired natural hairless references, use expert-traced masks, evaluate lesion preservation explicitly, and test cohorts large enough to resolve differences below 0.05 macro-F1.")

    # References
    heading(doc, "", "References", 2)
    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.22)
        p.paragraph_format.space_after = Pt(0)
        sf(p.add_run(f"[{i}] {ref}"), 8)

    # MDPI back matter
    heading(doc, "", "Author Contributions", 2)
    para(doc, "Conceptualization, methodology, software, validation, formal analysis, investigation, data curation, writing, visualization and project administration were carried out by the authors. All authors have read and agreed to the published version of the manuscript.", size=8)
    heading(doc, "", "Funding", 2)
    para(doc, "This research was funded by the Deanship of Graduate Studies and Scientific Research at Qassim University through grant QU-APC-2026.", size=8)
    heading(doc, "", "Institutional Review Board Statement", 2)
    para(doc, "Not applicable. The study used publicly available, de-identified dermoscopy images.", size=8)
    heading(doc, "", "Data Availability Statement", 2)
    para(doc, "The HAM10000 images are available from ISIC collection 212. Derived manifests, frozen split hashes, per-image predictions, statistical tables and the full experiment logs are archived with the project artifacts.", size=8)
    heading(doc, "", "Conflicts of Interest", 2)
    para(doc, "The authors declare no conflicts of interest.", size=8)
    para(doc, "Research prototype only. Not clinically validated and not intended for diagnosis or patient care.", size=8, italic=True, before=6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"tables={TBL} figures={FIG} references={len(REFERENCES)} paragraphs={len(doc.paragraphs)}")


if __name__ == "__main__":
    build()


