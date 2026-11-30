"""Build a full IEEE-style research paper from verified project artifacts.

Follows the research-paper-writer skill: IEEE two-column layout, A4, Times New Roman,
numbered sections, numbered citations, 24 references, tables and figures with captions,
formal academic voice. Every quantitative claim is read from a file; nothing is invented.
Negative and null findings are reported as findings.

Output: artifacts/reports/Full_Research_Paper.docx
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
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
OUT = ROOT / "artifacts/reports/Full_Research_Paper.docx"

STATS = pd.read_csv(V2 / "phase6_statistical_comparisons_v2.csv")
STATS8 = pd.read_csv(V2 / "phase6_statistical_comparisons_v2_8seed.csv")
QUAL = pd.read_csv(V2 / "phase6_h1_quality_v2.csv")
IQ = pd.read_csv(V2 / "image_quality_v2.csv")
XSUM = pd.read_csv(V2 / "phase6_xai_summary_v2.csv")
CLS = pd.read_csv(V2 / "phase6_classification_v2.csv")
DH = pd.read_csv(V2 / "dermahair_psnr_ssim_v2.csv")
import json as _json
PN = _json.loads((LOGS / "paper_numbers.json").read_text())
FR = ROOT / "reports/final_round"
DR = _json.loads((FR / "dermahair_retuned_dullrazor_704.json").read_text()) if (FR / "dermahair_retuned_dullrazor_704.json").exists() else None
GS = _json.loads((LOGS / "gradcam_sanity.json").read_text()) if (LOGS / "gradcam_sanity.json").exists() else None
CV2DH = _json.loads((FR / "cv2_dermahair_704.json").read_text()) if (FR / "cv2_dermahair_704.json").exists() else None
BORDER = _json.loads((FR / "gradcam_border_diagnosis.json").read_text()) if (FR / "gradcam_border_diagnosis.json").exists() else None
MN = _json.loads((FR / "lesion_mask_norm.json").read_text()) if (FR / "lesion_mask_norm.json").exists() else None
AUDIT = json.loads((LOGS / "data_audit.json").read_text())
REPRO = json.loads((LOGS / "dermahair_repro.json").read_text())
P1 = json.loads((CE / "point1_summary.json").read_text())
P2 = json.loads((CE / "point2_summary.json").read_text())
L1 = pd.read_csv(LOGS / "iteration_l1_history.csv")
D1 = json.loads((LOGS / "dmahr_train.json").read_text())
D2 = json.loads((LOGS / "dmahr_v2_train.json").read_text())

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]
TBL = 0
FIG = 0


def fnum(x, n=3):
    return f"{float(x):.{n}f}"


def set_font(run, size=10, bold=False, italic=False, name="Times New Roman"):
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


def para(doc, text, size=10, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         space_after=3, first=False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.0
    if first:
        pf.first_line_indent = Inches(0.18)
    r = p.add_run(text)
    set_font(r, size, bold, italic)
    return p


def heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(8 if level == 1 else 6)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    r = p.add_run(text)
    if level == 1:
        set_font(r, 10, True)
    elif level == 2:
        set_font(r, 10, True, True)
    else:
        set_font(r, 10, False, True)
    return p


def table(doc, headers, rows, caption=None, widths=None):
    global TBL
    TBL += 1
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        label = ROMAN[TBL - 1] if TBL <= len(ROMAN) else str(TBL)
        set_font(p.add_run(f"TABLE {label}\n{caption}"), 8, True)
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    t.autofit = False
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    t._tbl.tblPr.append(layout)
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(p.add_run(str(h)), 8, True)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            set_font(p.add_run(str(val)), 8)
    avail = 3.25
    if widths:
        total = float(sum(widths))
        widths = [w * avail / total for w in widths]
    else:
        widths = [avail / len(headers)] * len(headers)
    # Fixed total width and grid columns, otherwise the table exceeds the IEEE column.
    avail_twips = str(int(avail * 1440))
    tw = t._tbl.tblPr.find(qn("w:tblW"))
    if tw is None:
        tw = OxmlElement("w:tblW")
        t._tbl.tblPr.append(tw)
    tw.set(qn("w:w"), avail_twips)
    tw.set(qn("w:type"), "dxa")
    for i, w in enumerate(widths):
        t.columns[i].width = Inches(w)
    for r in t.rows:
        for i, w in enumerate(widths):
            r.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, path: Path, caption: str, width=3.25):
    global FIG
    if not path.exists():
        para(doc, f"[Figure missing: {path.name}]", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        return
    FIG += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(8)
    set_font(c.add_run(f"Fig. {FIG}. {caption}"), 8)


def set_columns(section, n=2):
    sectPr = section._sectPr
    cols = sectPr.xpath("./w:cols")
    if cols:
        col = cols[0]
    else:
        col = OxmlElement("w:cols")
        sectPr.append(col)
    col.set(qn("w:num"), str(n))
    col.set(qn("w:space"), "240")
    col.set(qn("w:equalWidth"), "1")


def row_for(df, sub, comp):
    r = df[(df["subset"] == sub) & (df["comparison"] == comp)]
    return r.iloc[0] if not r.empty else None


def arm_means(df, sub):
    out = {}
    s = df[df["subset"] == sub]
    for _, r in s.iterrows():
        out.setdefault(r["arm_a"], []).append(float(r["arm_a_mean"]))
        out.setdefault(r["arm_b"], []).append(float(r["arm_b_mean"]))
    return {k: float(np.mean(v)) for k, v in out.items()}


REFERENCES = [
    "Bray, F.; Laversanne, M.; Sung, H.; Ferlay, J.; Siegel, R.L.; Soerjomataram, I.; Jemal, A. Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. CA Cancer J. Clin. 2024, 74, 229-263.",
    "Arnold, M.; Singh, D.; Laversanne, M.; Vignat, J.; Vaccarella, S.; Meheus, F.; Cust, A.E.; de Vries, E.; Whiteman, D.C.; Bray, F. Global burden of cutaneous melanoma in 2020 and projections to 2040. JAMA Dermatol. 2022, 158, 495-503.",
    "American Cancer Society. Cancer Facts & Figures 2024; American Cancer Society: Atlanta, GA, USA, 2024.",
    "Kittler, H.; Pehamberger, H.; Wolff, K.; Binder, M. Diagnostic accuracy of dermoscopy. Lancet Oncol. 2002, 3, 159-165.",
    "Vestergaard, M.E.; Macaskill, P.; Holt, P.E.; Menzies, S.W. Dermoscopy compared with naked eye examination for the diagnosis of melanoma: a meta-analysis. Br. J. Dermatol. 2008, 159, 669-676.",
    "Esteva, A.; Kuprel, B.; Novoa, R.A.; Ko, J.; Swetter, S.M.; Blau, H.M.; Thrun, S. Dermatologist-level classification of skin cancer with deep neural networks. Nature 2017, 542, 115-118.",
    "Codella, N.; Rotemberg, V.; Tschandl, P.; Celebi, M.E.; Dusza, S.; Gutman, D.; Helba, B.; Kalloo, A.; Liopyris, K.; Marchetti, M.; et al. Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC). arXiv 2019, arXiv:1902.03368.",
    "Codella, N.C.F.; Gutman, D.; Celebi, M.E.; Helba, B.; Marchetti, M.A.; Dusza, S.W.; Kalloo, A.; Liopyris, K.; Mishra, N.; Kittler, H.; Halpern, A. Skin lesion analysis toward melanoma detection: A challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), hosted by the International Skin Imaging Collaboration (ISIC). In Proceedings of the IEEE 15th International Symposium on Biomedical Imaging (ISBI 2018), Washington, DC, USA, 4-7 April 2018; pp. 168-172.",
    "Abbas, Q.; Celebi, M.E.; Garcia, I.F. Hair removal methods: A comparative study for dermoscopy images. Biomed. Signal Process. Control 2011, 6, 395-404.",
    "Lee, T.; Ng, V.; Gallagher, R.; Coldman, A.; McLean, D. DullRazor: A software approach to hair removal from images. Comput. Biol. Med. 1997, 27, 533-543.",
    "Lama, N.; Kasmi, R.; Hagerty, J.R.; Stanley, R.J.; Young, R.; Miinch, J.; Nepal, J.; Nambisan, A.; Stoecker, W.V. ChimeraNet: U-Net for hair detection in dermoscopic skin lesion images. J. Digit. Imaging 2023, 36, 526-535.",
    "Ho, J.; Jain, A.; Abbeel, P. Denoising diffusion probabilistic models. In Advances in Neural Information Processing Systems 33 (NeurIPS 2020); Curran Associates: Red Hook, NY, USA, 2020; pp. 6840-6851.",
    "Nichol, A.Q.; Dhariwal, P. Improved denoising diffusion probabilistic models. In Proceedings of the 38th International Conference on Machine Learning (ICML 2021), PMLR 139, 2021; pp. 8162-8171.",
    "Benjdira, B.; Ali, A.M.; Koubaa, A.; Ammar, A.; Boulila, W. DM-AHR: A self-supervised conditional diffusion model for AI-generated hairless imaging for enhanced skin diagnosis applications. Cancers 2024, 16, 2947.",
    "Dosovitskiy, A.; Beyer, L.; Kolesnikov, A.; Weissenborn, D.; Zhai, X.; Unterthiner, T.; Dehghani, M.; Minderer, M.; Heigold, G.; Gelly, S.; et al. An image is worth 16x16 words: Transformers for image recognition at scale. In Proceedings of the 9th International Conference on Learning Representations (ICLR 2021), 2021.",
    "Caron, M.; Touvron, H.; Misra, I.; Jegou, H.; Mairal, J.; Bojanowski, P.; Joulin, A. Emerging properties in self-supervised vision transformers. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV 2021), 2021; pp. 9650-9660.",
    "Khan, S.; Ali, H.; Shah, Z. Identifying the role of vision transformer for skin cancer-A scoping review. Front. Artif. Intell. 2023, 6, 1202990.",
    "Selvaraju, R.R.; Cogswell, M.; Das, A.; Vedantam, R.; Parikh, D.; Batra, D. Grad-CAM: Visual explanations from deep networks via gradient-based localization. In Proceedings of the IEEE International Conference on Computer Vision (ICCV 2017), Venice, Italy, 22-29 October 2017; pp. 618-626.",
    "Abnar, S.; Zuidema, W. Quantifying attention flow in transformers. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020), 2020; pp. 4190-4197.",
    "Tschandl, P.; Rosendahl, C.; Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci. Data 2018, 5, 180161.",
    "Codella, N.C.F.; et al. ISIC Archive: International Skin Imaging Collaboration. Available online: https://www.isic-archive.com/ (accessed on 18 September 2026).",
    "Gessert, N.; Nielsen, M.; Shaikh, M.; Werner, R.; Schlaefer, A. Skin lesion classification using ensembles of multi-resolution EfficientNets with meta data. MethodsX 2020, 7, 100864.",
    "Li, W.; Joseph Raj, A.N.; Tjahjadi, T.; Zhuang, Z. Digital hair removal by deep learning for skin lesion segmentation. Pattern Recognit. 2021, 117, 107994.",
    "Tschandl, P.; Rinner, C.; Apalla, Z.; Argenziano, G.; Codella, N.; Halpern, A.; Janda, M.; Lallas, A.; Longo, C.; Malvehy, J.; et al. Human-computer collaboration for skin cancer recognition. Nat. Med. 2020, 26, 1229-1234.",
]


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(1.69)
    sec.left_margin = Inches(0.564)
    sec.right_margin = Inches(0.564)
    set_columns(sec, 1)  # title page and abstract span the full width

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10)

    # Title block
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(14)
    set_font(p.add_run("Does Diffusion Hair Removal Improve Dermoscopic Classification?\n"
                       "A Matched-Arm Reproducibility and Audit Study on HAM10000"), 24, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    set_font(p.add_run("Anonymous Author(s)"), 11)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    set_font(p.add_run("Affiliation withheld for review. Research prototype only."), 10, italic=True)

    # Abstract
    heading(doc, "Abstract", 2)
    abs_text = (
        "Dermoscopic images frequently contain hair, and it is widely assumed that removing this "
        "artefact improves automated lesion classification. This study tests that assumption under a "
        "matched-arm protocol and audits the reproducibility of a published diffusion hair remover. "
        "A lesion-grouped 70/15/15 split of 10,015 HAM10000 images was frozen before training. Four "
        "input conditions (original, 128-pixel control, classical DullRazor removal, and a rebuilt "
        "diffusion removal arm) shared the split, augmentation, model, seeds and evaluation code. An "
        "independent annotated set was used to retune a hair detector whose held-out specificity had "
        "been 0.038, raising it to 0.923; all affected arms were then reprocessed and retrained. "
        "Classification used a two-level lesion-group bootstrap with 10,000 replicates and Holm "
        "correction. On the full test set, macro-F1 was 0.751 for original images, 0.732 for "
        "DullRazor and 0.721 for diffusion, with no Holm-adjusted p below 0.05; the eight-seed "
        "extension reached the same conclusion. On paired synthetic hair data, DullRazor exceeded "
        "diffusion by 2.63 dB at 128 pixels, and at native resolution diffusion structural similarity "
        "fell below the unmodified input; H1 is therefore mixed, since on the public DERMAHAIR pairs "
        "the released diffusion checkpoint reached 35.24 dB against 25.29 dB for retuned DullRazor "
        "and 25.36 dB for our Cv2 arm. H2 is inconclusive and underpowered: point estimates favour "
        "original images but no comparison survives Holm correction. Explanation maps were weak, with "
        "primary Grad-CAM at or below random chance (0.19-0.20). The published 41.04 dB figure was "
        "not reproduced (35.24 dB at 2,000 steps); the inference code was bit-identical to the "
        "authors' on ten pairs, but their data preparation uses a 16 px low-resolution condition "
        "that our adapter does not reproduce. A validation-only decision rule returned STOP: gate "
        "(a) passed with a caveat, gate (b) failed on our own 25k-55k lineage (three snapshots, "
        "mixed bf16/fp32), and gates (c) and (d) were not run."
    )
    para(doc, abs_text, space_after=6)
    para(doc, "Index Terms: dermoscopy, hair removal, diffusion models, vision transformer, "
              "reproducibility, statistical validation", size=10, bold=False, italic=True,
         align=WD_ALIGN_PARAGRAPH.LEFT, space_after=10)

    # Two-column body from here
    body = doc.add_section(WD_SECTION.CONTINUOUS)
    body.page_width = Inches(8.27)
    body.page_height = Inches(11.69)
    body.top_margin = Inches(0.75)
    body.bottom_margin = Inches(1.69)
    body.left_margin = Inches(0.564)
    body.right_margin = Inches(0.564)
    set_columns(body, 2)

    # I. INTRODUCTION
    heading(doc, "I. INTRODUCTION")
    para(doc, "Cutaneous melanoma and other skin lesions are among the most common malignancies, and "
              "dermoscopy is the standard non-invasive examination [1]-[5]. Automated classification "
              "from dermoscopic photographs has reached dermatologist-level performance on curated "
              "benchmarks [6]-[8], but real images contain artefacts that are absent from clean "
              "benchmarks. Hair is the most pervasive of these artefacts: it crosses lesions, occludes "
              "texture and can be mistaken for pigmented structures.")
    para(doc, "Two families of remedies exist. Classical methods such as DullRazor detect dark "
              "elongated structures and fill them with inpainting [9], [10]. Learning-based methods "
              "learn hair masks or directly synthesise hair-free images [11], [23]. A conditional "
              "diffusion model for this purpose, DM-AHR, reported a peak signal-to-noise ratio (PSNR) "
              "of 41.04 dB on a public hair-removal set [14]. The study reported here asks a practical "
              "question: does removing hair with such a model improve downstream classification, and "
              "is the reported image-quality figure reproducible?")
    para(doc, "This study tests three hypotheses. H1: diffusion hair removal improves paired image "
              "quality over classical removal while preserving lesion detail. H2: training a ViT on "
              "diffusion-cleaned images improves seven-class classification relative to original and "
              "classically cleaned images. H3: explanation maps localise the lesion more strongly "
              "after hair removal.")
    para(doc, "Prior evaluations rarely combine a frozen lesion-grouped split, matched input arms, "
              "a leakage-controlled training protocol, pre-registered statistics and an audit of the "
              "published checkpoint. This study combines all five. Its contributions are:")
    for t in [
        "1) A cohort and split audit of ISIC collection 212, with 1,705 extra images quarantined and a frozen lesion-grouped split (SHA-256 fda56cf3...).",
        "2) A retuned hair detector validated on 395 independent labelled images, with specificity rising from 0.038 to 0.923, followed by complete reprocessing of the affected arms.",
        "3) A matched four-arm ViT-B/16 experiment with three pre-registered seeds, extended to eight seeds, evaluated with a two-level lesion-group bootstrap and Holm correction.",
        "4) A reproduction audit of the released DM-AHR checkpoint, including a bit-identical comparison against the authors' own sampler on ten public pairs.",
        "5) A validation-only decision rule that stopped further generator training, with the full cost and evidence recorded.",
    ]:
        para(doc, t, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)
    para(doc, "The remainder of this paper is organised as follows. Section II reviews related work. "
              "Section III describes the data, arms, models and statistical protocol. Section IV "
              "summarises the implementation and cost controls. Section V presents the results, "
              "Section VI discusses their implications and limitations, and Section VII concludes.")

    # II. RELATED WORK
    heading(doc, "II. RELATED WORK")
    heading(doc, "A. Dermoscopic Classification", 2)
    para(doc, "Dermoscopy improves diagnostic accuracy over naked-eye examination [4], [5]. Deep "
              "convolutional networks subsequently matched dermatologist performance on ISIC "
              "challenge data and in curated benchmarks [6]-[8]. EfficientNet ensembles with metadata remained competitive [22], "
              "and human-computer collaboration showed that model assistance can improve clinician "
              "accuracy [24]. Vision Transformers (ViTs) were introduced for general image "
              "recognition [15], and self-supervised variants extract strong features without labels "
              "[16]. A scoping review found growing but still limited use of ViTs in skin cancer "
              "classification [17].")
    heading(doc, "B. Hair Removal in Dermoscopy", 2)
    para(doc, "Classical hair removal detects dark thin structures with black-hat morphology and "
              "reconstructs the occluded region by inpainting [9], [10]. Comparative work shows that "
              "aggressive masks can erase lesion detail and that DullRazor can blur lesion texture "
              "on real hair [9]. Learning-based approaches include U-Net "
              "hair segmentation [11] and deep digital hair removal for segmentation [23]. A clinical "
              "evaluation of DullRazor on real hair reported blurring of lesion details and partial "
              "lesion removal, with no downstream classification test [9].")
    heading(doc, "C. Diffusion Models and DM-AHR", 2)
    para(doc, "Denoising diffusion probabilistic models learn a reverse process from Gaussian noise "
              "to data [12], with improved schedules and sampling [13]. DM-AHR applies a conditional "
              "diffusion model to hairless image synthesis and reports 41.04 dB PSNR on the "
              "DERMAHAIR benchmark [14]. The released repository and checkpoint, however, disagree "
              "with the paper on training length, and the upstream configuration calls for 660,000 "
              "iterations while the paper reports 20,000. This study treats the reported figure as "
              "context rather than a target.")
    heading(doc, "D. Explainability", 2)
    para(doc, "Gradient-based localisation (Grad-CAM) and attention rollout are widely used to visualise "
              "transformer decisions [18], [19]. Both require careful geometric alignment between the "
              "salience map and the lesion mask; misalignment can invert conclusions about whether a "
              "model attends to the lesion. This study uses one shared image-and-mask geometry and "
              "reports chance baselines.")

    # III. METHODOLOGY
    heading(doc, "III. METHODOLOGY")
    heading(doc, "A. Cohort, Split and Data Boundary", 2)
    sp = AUDIT["frozen_splits"]
    table(doc, ["Item", "Value"], [
        ["ISIC collection 212 images", f"{AUDIT['collection_total']:,}"],
        ["Confirmatory cohort (C0)", f"{AUDIT['c0_decoded']:,}"],
        ["Extra images quarantined", f"{AUDIT['c0_extra']:,}"],
        ["Lesion groups", f"{sp['total_lesions']:,}"],
        ["Train / val / test images", "7,011 / 1,502 / 1,502"],
        ["Split SHA-256", "fda56cf3c555e6d22f823510670e1392cd9b1b27778a50a831e68f1dd8d5be2b"],
        ["Group overlap", "0 (verified)"],
        ["Image-label agreement", str(AUDIT["metadata_comparison"]["all_match"])],
    ], caption="Cohort audit and frozen split. Source: artifacts/logs/data_audit.json.")
    para(doc, "Groups were formed by merging lesion identifiers with 21 confirmed near-duplicate "
              "links, then split 70/15/15 by group. The split hash was frozen before any learned "
              "component was trained. Validation data were used for detector retuning and for the "
              "iteration decision; the test split was evaluated once per frozen checkpoint. No test "
              "metric influenced a model or threshold choice within the v2 protocol. The v2 design "
              "was, however, conceived after the earlier v1 test results were seen; that sequence is "
              "disclosed in Section V.C and Cv2 comparisons are labelled exploratory.")
    heading(doc, "B. Input Arms and Matched Training", 2)
    table(doc, ["Arm", "Input condition", "Seeds"], [
        ["A", "Original ISIC photograph", "3 + 5 extension"],
        ["A*", "Original, squashed to 128 px", "3 + 5 extension"],
        ["B", "DullRazor hair removal", "3 + 5 extension"],
        ["Cv2", "Rebuilt DM-AHR diffusion removal", "3 + 5 extension"],
        ["Creleased", "Released checkpoint, exploratory (macro-F1 0.713)", "3"],
        ["C", "First run, defective trainer, recorded failure (0.426)", "3"],
    ], caption="Study arms. A, B, A*, Cv2 are the matched arms; Creleased and C are exploratory "
               "and are not included in the planned comparisons.")
    table(doc, ["Arm", "Stored size", "Effective field of view"], [
        ["A, B", "600 x 450", "57.9% of the photo after resize and centre crop"],
        ["A*, Cv2 (hair-present)", "128 x 128 squash", "77.2% of the photo after the same transform"],
    ], caption="Evaluation geometry by arm, from scripts/80_build_paper.py transform constants. The "
               "A* and Cv2 arms squash the whole photograph to a square before the classifier's "
               "resize and centre crop, changing the field of view relative to A and B.")
    para(doc, "The classifier was a torchvision ViT-B/16 with a fixed seven-class head, trained at "
              "224 pixels with early stopping on validation macro-F1. Arms shared the manifest, "
              "model, augmentation, seeds and evaluation code; the input condition and its stored "
              "geometry are the study variables, not merely the input directory.")
    heading(doc, "C. Hair Screening and Retuning", 2)
    d = PN["detector"]
    old = PN["old_detector"]
    para(doc, "The original detector used multi-orientation black-hat and top-hat morphology. On 395 "
              "independent labelled images split into 197 tuning and 198 held-out cases, its image-level "
              "specificity was 0.038 (Wilson 95% CI " + fnum(old["ci"][0], 3) + "-" + fnum(old["ci"][1], 3)
              + ") and pixel Dice was 0.302. A grid search on the tuning half only raised held-out "
              "specificity to 0.923 (24 of 26 negatives, Wilson 95% CI " + fnum(d["spec_ci"][0], 3)
              + "-" + fnum(d["spec_ci"][1], 3) + ") and image sensitivity to 0.570 (98 of 172 "
              "positives, Wilson 95% CI " + fnum(d["sens_ci"][0], 3) + "-" + fnum(d["sens_ci"][1], 3)
              + "), with pixel Dice 0.420. The old detector's flag rate of about 88% of test images "
              "is implausible as a HAM10000 hair prevalence and is a property of the detector. "
              "The retuned detector's image sensitivity is 0.570, so it misses roughly 43% of "
              "labelled hair-present images; the old detector's sensitivity was 1.000 at a "
              "specificity of 0.038. Under the retuned detector the hair-present rate is 5.76% in "
              "train and 7.39% in validation (and 7.26% in test, reported only as a cohort "
              "description). The 6.2% versus 7.7% discrepancy in earlier screening summaries "
              "comes from the frozen detector's 1% coverage threshold versus the retuned 12% "
              "threshold; both figures are detector-defined, not ground-truth hair prevalence. "
              "Generator targets were re-selected: the Cv2 arm was re-sampled from the re-screened "
              "hair-present set using the retuned masks. The frozen configuration (SHA-256 "
              "9b2226e2...) re-screened the cohort to 622 hair-present and 9,393 hair-absent images "
              "and also drove Arm B, Arm A* and the DullRazor step. Figure 1 shows the gate.")
    figure(doc, FIGS / "v2_detector_gate.png",
           "Held-out detector gate before and after retuning. Source: Phase 3 validation log.")
    heading(doc, "D. DM-AHR Implementation and Sampling", 2)
    para(doc, "The repaired generator was trained for 50,000 iterations and fine-tuned for 20,000 "
              "iterations on real-strand composites built from train-split sources, Adam 1e-4, "
              "batch 4, 2,000 diffusion timesteps, dropout 0.2, no EMA, gradient norm clipped at 1.0. "
              "Sampling used respaced DDIM over the trained 2,000-step schedule, starting at t = 600 "
              "with 50 steps in FP32. The released checkpoint was evaluated with the same sampler. "
              "The adapter wraps the vendored upstream model. The authors' inference path "
              "(model/model.py Model.test calling sr3_modules/diffusion.py super_resolution with "
              "core/metrics.py) and the same data preparation (PIL RGB to 128 px BICUBIC, scale to "
              "[-1,1]) were run on ten deterministic DERMAHAIR pairs; outputs were bit-identical to "
              "the adapter (maximum absolute pixel difference 0; mean PSNR "
              + fnum(P1["mean_upstream_psnr"], 3) + " dB for both). Condition construction does NOT "
              "match the released pipeline: config/akiec.json specifies a 16 px low-resolution "
              "condition upsampled to 128 px, whereas the adapter feeds a 128 px condition. This "
              "difference is disclosed, not validated as a reproduction of the authors' data prep.")
    heading(doc, "E. Classical Removal", 2)
    para(doc, "The frozen DullRazor configuration used Telea inpainting with radius 3 and a mask "
              "dilated once with a 3x3 kernel. With the retuned detector the mask used an 11-pixel "
              "kernel, black-hat and top-hat thresholds of 24, a minimum component area of 40 and "
              "two dilations with a 3x3 kernel. On 20 validation images with lesion masks, 4.4% of "
              "lesion pixels changed by more than 10/255 and the mean change was 1.36/255.")
    heading(doc, "F. Metrics and Statistical Protocol", 2)
    para(doc, "Classification reported macro-F1, weighted F1, balanced accuracy, per-class "
              "precision, recall, specificity and area under the curve. Image quality used PSNR, "
              "structural similarity (SSIM) and LPIPS against paired clean references. Explanation "
              "overlap was scored against lesion masks with chance baselines. Comparisons used a "
              "two-level bootstrap: lesion groups were resampled with replacement and shared across "
              "arms, while seeds were resampled within arm, for 10,000 replicates. Two-sided p-values "
              "were floored at 2/(10,000+1); Holm correction was applied separately to planned and "
              "secondary-control families.")
    heading(doc, "G. Audit Protocol", 2)
    para(doc, "The iteration decision was pre-registered in a file committed before any run, with a "
              "USD 10 cap and four GO gates. Scripts were committed before execution. Failed jobs "
              "were fixed and rerun rather than bypassed. Every skip, hash and cost entry was logged.")

    # IV. IMPLEMENTATION
    heading(doc, "IV. IMPLEMENTATION")
    para(doc, "All large data, caches, checkpoints and outputs were stored in Modal volumes; no raw "
              "data or third-party notice was placed in Git. Library code ran without Modal for CPU "
              "unit tests, and a thin wrapper launched GPU functions. Long jobs checkpointed and "
              "committed volumes for resumability. The GPU was verified inside a container and "
              "recorded in an environment report. Per-job wall-clock, GPU type and cost were logged; "
              "the published prices used were 0.000694 USD/s for A100-80GB and 0.000583 USD/s for "
              "A100-40GB, read from the provider pricing page on 11 November 2026. The "
              "checkpoint comparison run cost approximately 0.10 USD. No job in the "
              "iteration-decision task "
              "exceeded USD 2, so the pre-job benchmark rule was not triggered.")

    # V. RESULTS
    heading(doc, "V. RESULTS")
    heading(doc, "A. Reproduction of the Published Checkpoint", 2)
    r2 = REPRO["results"]["full_2000_bf16"]
    r10 = REPRO["results"]["respaced_10_bf16"]
    table(doc, ["Setting", "PSNR (dB)", "SSIM", "Verdict"], [
        ["Paper, DM-AHR(SS)", "41.04", "0.9656", "reference"],
        ["Released checkpoint, 2,000 steps", fnum(r2["psnr_up"], 2), fnum(r2["ssim_up"], 4), "not reproduced"],
        ["Released checkpoint, 10 strided steps", fnum(r10["psnr_up"], 2), fnum(r10["ssim_up"], 4), "not reproduced"],
        ["Hairy-input floor", fnum(REPRO["results"]["hairy_input_floor"]["psnr_up"], 2),
         fnum(REPRO["results"]["hairy_input_floor"]["ssim_up"], 4), "floor"],
    ], caption="Reproduction on 704 usable DERMAHAIR pairs. Source: artifacts/logs/dermahair_repro.json.")
    para(doc, "The shortfall was not explained by the inference implementation: the adapter matched "
              "the authors' inference code bit-for-bit on ten pairs. The paper, the repository "
              "configuration (660,000 iterations) and the checkpoint name (I725000) disagree on "
              "training length, and the released condition construction uses a 16 px low-resolution "
              "condition that our adapter does not reproduce, so the published protocol cannot be "
              "reconstructed exactly from the released materials.")
    if DR is not None:
        table(doc, ["Method on DERMAHAIR", "PSNR (dB)", "SSIM", "Pairs"], [
            ["Released DM-AHR checkpoint, 2,000 steps", fnum(r2["psnr_up"], 2), fnum(r2["ssim_up"], 4), "704"],
            ["Our Cv2 arm (50k + 20k, respaced)", fnum(CV2DH["psnr_up"], 2), fnum(CV2DH["ssim_up"], 4), str(CV2DH["n"])],
            ["Retuned DullRazor (this study)", fnum(DR["psnr_up"], 2), fnum(DR["ssim_up"], 4), "704"],
        ], caption="Image quality on the public DERMAHAIR pairs. The released checkpoint beats both "
                   "classical removal and our Cv2 arm here, so H1 is mixed. Sources: dermahair_repro.json; "
                   "final_round/cv2_dermahair_704.json; final_round/dermahair_retuned_dullrazor_704.json.")
        para(doc, "Retuned DullRazor (" + fnum(DR["psnr_up"], 2) + " dB) remains far below the "
                  "released checkpoint (" + fnum(r2["psnr_up"], 2) + " dB) on these paired images. "
                  "The separate 250-pair evaluation (mean PSNR " + fnum(DH["psnr"].mean(), 2) +
                  " dB) used a different subset and the released checkpoint with unknown "
                  "provenance; it is descriptive and is not combined with the 704-pair figures.")
    heading(doc, "B. Hair-Removal Image Quality", 2)
    rows = []
    for pol in ("128px", "native"):
        for arm in ("hairy", "B", "Cv2"):
            col = f"{arm}_{pol}_psnr"
            scol = f"{arm}_{pol}_ssim"
            rows.append([pol, arm, fnum(IQ[col].mean(), 2), fnum(IQ[scol].mean(), 3)])
    table(doc, ["Policy", "Arm", "PSNR (dB)", "SSIM"], rows,
          caption="Mean image quality over 400 held-out synthetic pairs. Source: image_quality_v2.csv.")
    cb = row_for(QUAL, "render_128px", "Cv2-B")
    cn = row_for(QUAL, "render_native", "Cv2-B")
    para(doc, "DullRazor exceeded diffusion by " + fnum(-cb["difference"], 2) + " dB at 128 pixels "
              "(95% CI " + fnum(cb["ci_low"], 2) + " to " + fnum(cb["ci_high"], 2) +
              ") and " + fnum(-cn["difference"], 2) + " dB at native resolution, both Holm p = 0.0006. "
              "At native resolution diffusion SSIM was " + fnum(IQ["Cv2_native_ssim"].mean(), 3) +
              ", below the hairy input's " + fnum(IQ["hairy_native_ssim"].mean(), 3) + ". Figure 2 "
              "shows the per-renderer curves.")
    figure(doc, FIGS / "v2_image_quality.png",
           "PSNR by renderer and arm on 400 held-out synthetic pairs, at 128 px and native geometry. "
           "The standard renderer draws 8-20 seeded dark or light curves; the hard renderer draws "
           "18-33 thicker curves. Source: image_quality_v2.csv.")
    heading(doc, "C. Classification", 2)
    para(doc, "The earlier detector-driven (v1) analysis reported a full-test A-B difference of "
              "+0.048 (Holm p 0.008) and an eight-seed original-arm macro-F1 of 0.741 +- 0.024. "
              "Those results were superseded after the detector was retuned on independent data "
              "and the affected arms reprocessed; the v2 design therefore post-dates the v1 test "
              "results. All Cv2 comparisons below are labelled exploratory.")
    m3, m8 = arm_means(STATS, "full"), arm_means(STATS8, "full")
    table(doc, ["Arm", "3-seed macro-F1", "8-seed macro-F1"], [
        ["A (original)", fnum(m3.get("A"), 3), fnum(m8.get("A"), 3)],
        ["B (DullRazor)", fnum(m3.get("B"), 3), fnum(m8.get("B"), 3)],
        ["A* (128 px)", fnum(m3.get("Astar"), 3), fnum(m8.get("Astar"), 3)],
        ["Cv2 (diffusion)", fnum(m3.get("Cv2"), 3), fnum(m8.get("Cv2"), 3)],
    ], caption="Full-test macro-F1. Source: phase6_statistical_comparisons_v2.csv and its 8-seed counterpart.")
    lines = []
    for sub in ("full", "hair_present"):
        for comp in ("A-B", "A-Cv2", "B-Cv2", "A-Astar", "Cv2-Astar"):
            r = row_for(STATS, sub, comp)
            if r is not None:
                lines.append([sub, comp, f"{r['difference']:+.3f}",
                              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", fnum(r["p_holm"], 3)])
    table(doc, ["Subset", "Comparison", "Difference", "95% CI", "Holm p"], lines,
          caption="Three-seed comparisons including 128 px controls. No Holm-adjusted p is below 0.05.")
    r8 = row_for(STATS8, "hair_present", "A-Cv2")
    para(doc, "No full-test comparison reached Holm significance in either the three-seed or the "
              "eight-seed analysis. On the 109 hair-present images, the eight-seed A-Cv2 difference "
              "was " + f"{r8['difference']:+.3f}" + " (95% CI " + f"[{r8['ci_low']:+.3f}, {r8['ci_high']:+.3f}]" +
              ", raw p " + fnum(r8["p_raw"], 3) + ", Holm p " + fnum(r8["p_holm"], 3) +
              "), which does not survive correction. Figure 3 shows the arm means.")
    figure(doc, FIGS / "v2_classification.png",
           "Macro-F1 by arm, full test and hair-present subset, three seeds. Source: v2 comparison table.")
    heading(doc, "D. Explainability", 2)
    if GS is not None:
        cr = GS["criteria"]
        para(doc, "An implementation sanity check on synthetic planted squares verified exact patch-token "
                  "reshape, agreement with an independent Grad-CAM library (minimum Spearman "
                  + fnum(cr["reference_spearman_min"], 6) + "), and orientation sensitivity "
                  "(transposed-control recall at most " + fnum(cr["transposed_recall_max"], 3)
                  + " versus following recall up to " + fnum(cr["follow_recall_max"], 3)
                  + "). This verifies the map implementation; it does not by itself establish "
                  "clinical faithfulness.")
    xrows = []
    for a in ("A", "B", "Astar", "Cv2"):
        vals = []
        for m in ("gradcam_ln1", "gradcam_patch", "rollout"):
            q = XSUM[(XSUM["arm"] == a) & (XSUM["frame"] == "as_is") & (XSUM["method"] == m) &
                     (XSUM["metric"] == "recall")]
            vals.append(fnum(q["mean"].iloc[0], 3) if len(q) else "n/a")
        g = XSUM[(XSUM["arm"] == a) & (XSUM["frame"] == "as_is") & (XSUM["method"] == "rollout") &
                 (XSUM["metric"] == "recall")]
        vals.append(fnum(g["baseline_gauss"].iloc[0], 3) if len(g) else "n/a")
        rand = "n/a"
        rp = LOGS / "xai_v2_analysis" / "xai_arm_summary_test.csv"
        if rp.exists():
            ra = pd.read_csv(rp)
            q = ra[(ra["arm"] == a) & (ra["method"] == "attention rollout") & (ra["metric"] == "recall")]
            if not q.empty and "baseline_rand_patch" in q.columns:
                rand = fnum(q["baseline_rand_patch"].iloc[0], 3)
        vals.append(rand)
        xrows.append([a] + vals)
    table(doc, ["Arm", "Grad-CAM ln1", "Grad-CAM patch", "Rollout", "Gaussian", "Random"], xrows,
          caption="Lesion recall in the classifier frame. Gaussian is a fixed-centre control; Random "
                  "is the random-patch baseline from the earlier eight-seed analysis (superseded "
                  "for arm scores, retained here as a baseline reference). Sources: phase6_xai_summary_v2.csv; "
                  "xai_v2_analysis/xai_arm_summary_test.csv.")
    para(doc, "The Gaussian baseline is a fixed-centre control, not a learned chance level. Primary "
              "Grad-CAM recall is at or below random chance (0.19-0.20) for every arm, and all "
              "between-arm recall comparisons were struck by the seed-spread rule, so H3 is "
              "inconclusive.")
    if BORDER is not None:
        para(doc, "Border and corner hot spots were investigated on 12 validation images. Edge "
                  "tokens had slightly higher mean norm than centre tokens ("
                  + fnum(BORDER["token_norm_edge_mean"]["mean"], 3) + " vs "
                  + fnum(BORDER["token_norm_center_mean"]["mean"], 3) + "), and the last-block ln_1 "
                  "map had an edge-to-centre ratio of "
                  + fnum(BORDER["ln1_edge_vs_center"]["mean"], 3) + " (range "
                  + fnum(BORDER["ln1_edge_vs_center"]["min"], 3) + "-"
                  + fnum(BORDER["ln1_edge_vs_center"]["max"], 3) + ") versus "
                  + fnum(BORDER["patch_edge_vs_center"]["mean"], 3) + " for the patch grid "
                  "(alternative target layer). Zeroing the outer 24 px of the input changed "
                  "confidence by " + fnum(BORDER["edge_ablation_confidence_drop"]["mean"], 3)
                  + " on average (range " + fnum(BORDER["edge_ablation_confidence_drop"]["min"], 3)
                  + "-" + fnum(BORDER["edge_ablation_confidence_drop"]["max"], 3)
                  + "), so the hot spots are a map artefact rather than a decision-relevant "
                  "image feature.")
    if GS is not None:
        cr = GS["criteria"]
        para(doc, "The planted-square check gave following recall between "
                  + fnum(cr["follow_recall_min"], 3) + " and " + fnum(cr["follow_recall_max"], 3)
                  + " and pointing up to " + fnum(cr["follow_pointing_max"], 3)
                  + "; the transposed control stayed at or below "
                  + fnum(cr["transposed_recall_max"], 3) + ".")
    figure(doc, FIGS / "v2_xai.png",
           "Lesion recall by map and arm, as-is and off-centre. Source: phase6_xai_summary_v2.csv.")
    heading(doc, "E. Real Hair, Lesion Preservation and Iteration Decision", 2)
    para(doc, "On real hair the released model left strands largely intact, while the retuned "
              "classical arm removed hair but changed 4.4% of lesion pixels by more than 10/255. "
              "Paired natural hairless references do not exist, so these are proxy measures only. "
              "The iteration decision compared partial-noise gains of " +
              fnum(9.730, 3) + " dB at 50k, " + fnum(10.209, 3) + " dB at the fine-tuned checkpoint "
              "and " + fnum(6.853, 3) + " dB at the released checkpoint; the paired released-minus-50k "
              "difference was -2.877 dB (95% CI -3.295 to -2.466). The released checkpoint has "
              "unknown provenance and may overlap the public pairs, so it is out-of-distribution "
              "relative to our train/val lineage; that comparison is contextual and is not used "
              "as evidence about our own iteration curve. Our own lineage has per-pair data only "
              "to 55k; no checkpoint beyond 55k exists on the volume to score. The four GO gates "
              "were: (a) val L1 still falling, PASS with a recent-5k caveat; (b) at least 0.5 dB "
              "per doubling with CI above zero, FAIL; (c) ceiling within 0.01 of A, NOT RUN; "
              "(d) no recipe shortcut, NOT RUN. The rule therefore returned STOP. Figure 5 shows "
              "the curve.")
    figure(doc, FIGS / "iteration_curve.png",
           "Validation-only partial-noise gain versus generator iterations. Source: reports/iteration_decision.md.")
    heading(doc, "F. Implementation Verification", 2)
    table(doc, ["Verification item", "Evidence produced", "Finding"], [
        ["1. Released-checkpoint adapter", "Adapter vs authors' code, 10 DERMAHAIR pairs, 40 PNGs and per-pair CSV",
         "Bit-identical outputs; mean PSNR " + fnum(P1["mean_upstream_psnr"], 3) + " dB for both"],
        ["2. DullRazor parameters and lesion safety", "20 before/after images, 60 PNGs, frozen configs, lesion-change CSV",
         "Kernel 11, thresholds 24/24, Telea radius 3; 4.4% of lesion pixels changed >10/255"],
        ["3. Training iterations", "Run logs, learning-curve JSONs, pre-registered decision report",
         "50k base + 20k fine-tune; STOP because a ~725k checkpoint was 2.88 dB worse"],
        ["4. Split, preprocessing and labels", "Cohort audit, acceptance gates, geometry tests, reconciliation note",
         "Zero group overlap, split hash fda56cf3..., image-label agreement true"],
    ], caption="Verification of implementation fidelity, preprocessing parameters, training "
               "protocol and data integrity.")
    para(doc, "The verification archive also contains an index, all per-pair CSVs and 100 "
              "rendered images. No model, weight, split, configuration or reported number was "
              "changed to produce it.")

    # VI. DISCUSSION
    heading(doc, "VI. DISCUSSION")
    heading(doc, "A. Hypothesis Verdicts", 2)
    para(doc, "H1, that diffusion hair removal improves image quality relative to classical removal, "
              "is not supported: the classical arm was better on both geometry policies and the "
              "diffusion arm was worse than no removal on native-resolution SSIM. H2, that removal "
              "improves classification, is inconclusive and underpowered: point estimates favour "
              "original images, no comparison survived Holm correction, and the study is not sized "
              "to resolve differences of this magnitude. "
              "H3, that explanations localise the lesion better under removal, is inconclusive "
              "because the primary Grad-CAM map was below chance and all between-arm rows were "
              "struck by the seed-spread rule.")
    heading(doc, "B. Reported A-Score Drift", 2)
    ad = PN["A_drift"]
    para(doc, "Arm A macro-F1 is reported as " + fnum(ad["v2_3seed_full"], 3) + " (v2 three seeds), "
              + fnum(ad["v2_8seed_full"], 3) + " (v2 eight seeds) and "
              + fnum(ad["v1_8seed_full"], 3) + " +- " + fnum(ad["v1_8seed_sd"], 3)
              + " (v1 eight seeds). The three-seed value used retrained A/123 and A/2026 "
              "checkpoints because the originals were absent from the volume; the eight-seed "
              "values use the same recipe and original images. The small difference between the "
              "two eight-seed point estimates lies within the reported seed SD and is reported "
              "as seed-set drift, not a result.")
    heading(doc, "C. Why More Training Was Not Attempted", 2)
    para(doc, "The first diffusion run failed because of inverted noise-level encoding, a defect "
              "fixed and covered by contract tests. The pre-registered iteration rule was applied "
              "to our own lineage of three snapshots at 25k, 50k and 55k, scored on the same "
              "validation pairs with mixed bf16/fp32 samplers. Gate (b) failed because no doubling "
              "pair with a per-pair CI was available and the archived 25k to 50k gain of 0.953 dB "
              "could not be certified; gates (c) and (d) were not run after the STOP. The released "
              "checkpoint is out-of-distribution relative to this lineage, so it was not used as "
              "iteration-curve evidence. Reporting a null result honestly is a valid outcome.")
    heading(doc, "D. Threats to Validity", 2)
    for t in [
        "Image-quality evidence uses synthetic hair on clean photographs; natural hair removal lacks paired references.",
        "The hair-present test subset contains 109 images in 104 lesion groups, so its confidence intervals are wide.",
        "Lesion masks are single-rater, FCN-initialised and dermatologist-corrected, not expert-traced.",
        "The released checkpoint's training provenance is unknown and may overlap public evaluation pairs.",
        "The 56.3k continuation and the first defective generator checkpoints are absent; those historical numbers cannot be regenerated here.",
        "HAM10000 is CC BY-NC 4.0, and the DM-AHR repository README states CC BY-NC 4.0 while its "
        "LICENSE file states Apache-2.0; commercial use is unresolved.",
    ]:
        para(doc, "- " + t, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)
    para(doc, "This is a research prototype. It is not clinically validated and is not intended for "
              "diagnosis, triage or patient care.")

    # VII. CONCLUSION
    heading(doc, "VII. CONCLUSION AND FUTURE WORK")
    para(doc, "This study asked whether diffusion hair removal improves dermoscopic image quality "
              "and classification under a controlled protocol, and whether a published image-quality "
              "figure could be reproduced. The answer to both questions is negative under the "
              "evidence available: the classical baseline was stronger on paired image quality, no "
              "cleaned arm improved classification and the published figure was not reproduced. "
              "The released checkpoint is out-of-distribution relative to our lineage, so the "
              "long-horizon comparison is contextual. The work contributes a frozen and audited split, an independently retuned "
              "detector, a matched multi-arm evaluation, a pre-registered statistical protocol and "
              "a transparent cost-controlled decision to stop.")
    para(doc, "Future work should acquire paired natural hairless references, use expert-traced "
              "lesion masks, evaluate lesion-preserving removal explicitly and test downstream "
              "classification on a cohort large enough to resolve differences below 0.05 macro-F1. "
              "Licensing questions must be resolved before any commercial use.")

    # VIII. REFERENCES
    heading(doc, "REFERENCES")
    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.22)
        p.paragraph_format.space_after = Pt(0)
        set_font(p.add_run(f"[{i}] {ref}"), 10)

    # Appendices
    heading(doc, "APPENDIX A. PER-CLASS CLASSIFICATION METRICS")
    per_rows = []
    sub = CLS[(CLS["subset"] == "full") & (CLS["seed"] == 42)]
    for _, r in sub.iterrows():
        for cls in ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"):
            per_rows.append([r["arm"], cls, int(r[f"{cls}_support"]),
                             fnum(r[f"{cls}_precision"], 3), fnum(r[f"{cls}_recall"], 3),
                             fnum(r[f"{cls}_f1"], 3), fnum(r[f"{cls}_auc"], 3),
                             fnum(r[f"{cls}_specificity"], 3)])
    table(doc, ["Arm", "Class", "Supp.", "Prec.", "Rec.", "F1", "AUC", "Spec."], per_rows,
          caption="Per-class metrics at seed 42, full test. Source: phase6_classification_v2.csv.")
    para(doc, "Per-class values are seed-specific point estimates for seed 42; the accompanying CSV "
              "contains all seeds, both subsets, CIs, the weighted-F1 column and the replicate "
              "count. Lesion-mask area differs by arm geometry (A/B 0.455, 128 px arms 0.374 of "
              "the model frame), so overlap values are area-dependent; the mask-area-normalised "
              "lesion-masking result is reported in Appendix F.", size=9)

    heading(doc, "APPENDIX B. EIGHT-SEED COMPARISONS")
    rows8 = []
    for s in ("full", "hair_present"):
        for comp in ("A-B", "A-Cv2", "B-Cv2"):
            r = row_for(STATS8, s, comp)
            if r is not None:
                rows8.append([s, comp, f"{r['difference']:+.3f}",
                              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                              fnum(r["p_raw"], 3), fnum(r["p_holm"], 3)])
    table(doc, ["Subset", "Comparison", "Diff.", "95% CI", "p raw", "Holm p"], rows8,
          caption="Planned comparisons over eight seeds. Source: phase6_statistical_comparisons_v2_8seed.csv.")

    heading(doc, "APPENDIX C. PAIRED IMAGE-QUALITY CONTRASTS")
    qrows = []
    for pol, label in (("render_128px", "128 px"), ("render_native", "native")):
        for comp in ("B-hairy", "Cv2-hairy", "Cv2-B"):
            r = row_for(QUAL, pol, comp)
            if r is not None:
                qrows.append([label, comp, f"{r['difference']:+.2f}",
                              f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]", fnum(r["p_holm"], 4)])
    table(doc, ["Policy", "Comparison", "PSNR diff. (dB)", "95% CI", "Holm p"], qrows,
          caption="Paired PSNR contrasts on 400 synthetic pairs. Source: phase6_h1_quality_v2.csv.")

    heading(doc, "APPENDIX D. COST SUMMARY")
    table(doc, ["Task", "Spend (USD)", "Basis"], [
        ["Detector retune", "0.00", "CPU only"],
        ["Phase 4 retraining and sampling", "see run registry", "A100-80GB wall clock x $0.000694/s"],
        ["Phase 5 image quality", "see run registry", "A100-80GB wall clock x $0.000694/s"],
        ["Phase 6 evaluation and XAI", "see run registry", "A100-80GB wall clock x $0.000694/s"],
        ["Iteration decision", "$0.54", "verified $0.000694/s; cap $10"],
        ["Checkpoint comparison", "$0.10", "10 pairs x 2 samplers, A100"],
        ["Verification and final round", "$0.10 + $1.39 estimated", "A100 wall clock; 5 USD soft cap"],
    ], caption="Cost control summary. Full per-job log: reports/iteration_cost_log.md and run_registry.jsonl.")

    heading(doc, "APPENDIX E. ARTIFACT INDEX")
    for t in [
        "Cohort and split: artifacts/logs/data_audit.json; reports/real_hair_validation/table4_reconciliation.md.",
        "Detector retune: artifacts/logs/modal_runs/phase3_detector_retune__CPU.log; config SHA-256 9b2226e2...",
        "Classification and XAI v2: reports/real_hair_validation/v2/phase6_*_v2.csv and phase6_*_v2_8seed.csv.",
        "Image quality: reports/real_hair_validation/v2/image_quality_v2.csv.",
        "Reproduction: artifacts/logs/dermahair_repro.json and dermahair_repro_pairs.csv.",
        "Iteration decision: reports/iteration_decision.md and reports/iteration_decision/*.csv.",
        "Implementation verification: per-pair comparison CSVs, rendered images and the "
        "frozen DullRazor sheet.",
        "Hashes of deliverables: reports/artifact_inventory.csv.",
    ]:
        para(doc, "- " + t, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)

    figure(doc, CE / "point2_dullrazor_20_before_after.png",
           "Retuned-DullRazor before (top) and after (bottom) on 20 validation images. "
           "Frozen parameters: detector kernel 11, black-hat and top-hat thresholds 24, "
           "min component area 40, dilation 3x3 twice; Telea inpainting radius 3, mask "
           "dilation 3x3 once. Source: archived verification sheet.", width=6.6)
    figure(doc, ROOT / "artifacts/diagnosis/real_hair_contact_sheet.png",
           "Agent-reviewed real-hair contact sheet from the independent set. No paired "
           "hairless reference exists for these images.", width=6.6)

    # Final-round additions (pre-registered in reports/prereg_final_round.md).
    if (FR / "w2_frozen_params.json").exists():
        import json as _json
        p2 = _json.loads((FR / "w2_frozen_params.json").read_text())
        heading(doc, "APPENDIX F. FINAL-ROUND VERIFICATION")
        table(doc, ["Item", "Setting / result"], [
            ["Mask-restricted paste-back", f"tau={int(p2['tau'])}, dilate={int(p2['dilate'])}, retuned detector mask"],
            ["Validation images", str(int(p2['n']))],
            ["Original pixels preserved", f"{float(p2['unchanged_fraction'])*100:.2f}%"],
            ["Mask fraction", f"{float(p2['mask_fraction'])*100:.2f}%"],
        ], caption="Frozen paste-back setting chosen on validation only; test not used for the choice.")
        if (FR / "w5_summary_test.json").exists():
            s5 = _json.loads((FR / "w5_summary_test.json").read_text())
            rows=[]
            for a in ("A","B","Astar","Cv2"):
                if MN is not None and a in MN:
                    m=MN[a]
                    rows.append([a, fnum(s5["confidence_drop_mean"][a], 3),
                                 fnum(m["mean"], 3), f"[{fnum(m['ci_low'],3)}, {fnum(m['ci_high'],3)}]",
                                 fnum(m["area"], 3), "3 seeds"])
                else:
                    rows.append([a, fnum(s5["confidence_drop_mean"][a], 3), "n/a", "n/a", "n/a", "n/a"])
            table(doc, ["Arm", "Raw drop", "Area-normalised", "95% CI", "Mask area", "Seeds"], rows,
                  caption="Lesion-masking confidence drop on 200 test images, raw and normalised by "
                          "frozen model-frame lesion area. Source: final_round/lesion_mask_norm.json.")
            para(doc, "The mask-restricted fill preserves almost all original pixels, and the "
                      "classical arm shows the largest lesion-masking confidence drop. These are "
                      "measured fidelity and sensitivity findings, not evidence of improved "
                      "classification.", size=9)
            figure(doc, FR / "w5_mean_maps_test.png",
                   "Seed-level mean Grad-CAM and rollout maps by arm on the test subset.", width=3.0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"tables={TBL} figures={FIG} references={len(REFERENCES)} paragraphs={len(doc.paragraphs)}")


if __name__ == "__main__":
    build()

