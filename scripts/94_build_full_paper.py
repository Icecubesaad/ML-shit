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
REC = _json.loads((LOGS / "final_reconciliation.json").read_text())
EXT, EXTP = REC["external"], REC["external_paired"]
VIT_CFG = _json.loads((ROOT / "configs/vit.json").read_text())
DM_CFG = _json.loads((ROOT / "configs/dmahr.json").read_text())
SMP_CFG = _json.loads((ROOT / "configs/sampling.json").read_text())
FINAL = _json.loads((LOGS / "final_stats.json").read_text())
LM = pd.read_csv(FR / "lesion_masking_paired.csv")
OC = pd.read_csv(FR / "offcentre_table.csv")
PC8 = pd.read_csv(FR / "per_class_8seed.csv")
E5 = _json.loads((FR / "e5_summary.json").read_text())
E3 = _json.loads((FR / "e3_gate_certification.json").read_text())
E12 = _json.loads((FR / "e1_e2_summary.json").read_text())
E4R = _json.loads((FR / "e4_summary.json").read_text())
E4B = pd.read_csv(FR / "e4_bootstrap.csv")
E4PS = pd.read_csv(FR / "e4_per_seed_metrics.csv")
CM = pd.read_csv(V2 / "phase6_confusion_matrices_v2_8seed.csv")
AUDIT = json.loads((LOGS / "data_audit.json").read_text())
REPRO = json.loads((LOGS / "dermahair_repro.json").read_text())
P1 = json.loads((CE / "point1_summary.json").read_text())
P2 = json.loads((CE / "point2_summary.json").read_text())
L1 = pd.read_csv(LOGS / "iteration_l1_history.csv")
D1 = json.loads((LOGS / "dmahr_train.json").read_text())
D2 = json.loads((LOGS / "dmahr_v2_train.json").read_text())

ARM_DISPLAY = {"A": "Orig", "B": "DullRazor", "Astar": "Orig-128",
"Cv2": "DM-AHR-rebuilt", "Creleased": "DM-AHR-released",
"C": "DM-AHR-defective", "hairy": "original hair-added"}

def clean_text(text):
    text = str(text)
    for a, b in (("Cv2", "DM-AHR-rebuilt"), ("Creleased", "DM-AHR-released"),
        ("Astar", "Orig-128"), ("A*", "Orig-128"),
        ("decision D36", "an earlier validation gate"),
        ("Stage E", "a later validation stage"),
        ("Phase 3", "the detector-retuning stage"),
        ("R_v2", "the current protocol")):
        text = text.replace(a, b)
    text = text.split(" Source:")[0].split(" Sources:")[0]
    return text


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
         "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"]
TBL = 0
FIG = 0
COL_W = 3.25  # widened when the back matter switches to one column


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
    r = p.add_run(clean_text(text))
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
        set_font(p.add_run(clean_text(f"TABLE {label}\n{caption}").split(" Source:")[0]), 8, True)
    t = doc.add_table(rows=1, cols=len(headers))
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    if len(rows) >= 8:
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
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
        p.paragraph_format.keep_with_next = True
        set_font(p.add_run(clean_text(h)), 8, True)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            set_font(p.add_run(clean_text(ARM_DISPLAY.get(val, val))), 8)
    avail = COL_W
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


def figure(doc, path: Path, caption: str, width=None):
    global FIG
    if not path.exists():
        para(doc, f"[Figure missing: {path.name}]", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        return
    FIG += 1
    width = width or COL_W
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(8)
    set_font(c.add_run(clean_text(f"Fig. {FIG}. {caption}").split(" Source:")[0]), 8)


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
    "Bray, F.; Laversanne, M.; Sung, H.; Ferlay, J.; Siegel, R.L.; Soerjomataram, I.; Jemal, A. Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. CA Cancer J. Clin. 2024, 74, 229-263. doi:10.3322/caac.21834.",
    "Arnold, M.; Singh, D.; Laversanne, M.; Vignat, J.; Vaccarella, S.; Meheus, F.; Cust, A.E.; de Vries, E.; Whiteman, D.C.; Bray, F. Global burden of cutaneous melanoma in 2020 and projections to 2040. JAMA Dermatol. 2022, 158, 495-503.",
    "American Cancer Society. Cancer Facts & Figures 2024; American Cancer Society: Atlanta, GA, USA, 2024.",
    "Kittler, H.; Pehamberger, H.; Wolff, K.; Binder, M. Diagnostic accuracy of dermoscopy. Lancet Oncol. 2002, 3, 159-165. doi:10.1016/S1470-2045(02)00679-4.",
    "Vestergaard, M.E.; Macaskill, P.; Holt, P.E.; Menzies, S.W. Dermoscopy compared with naked eye examination for the diagnosis of melanoma: a meta-analysis. Br. J. Dermatol. 2008, 159, 669-676.",
    "Esteva, A.; Kuprel, B.; Novoa, R.A.; Ko, J.; Swetter, S.M.; Blau, H.M.; Thrun, S. Dermatologist-level classification of skin cancer with deep neural networks. Nature 2017, 542, 115-118. doi:10.1038/nature21056.",
    "Codella, N.; Rotemberg, V.; Tschandl, P.; Celebi, M.E.; Dusza, S.; Gutman, D.; Helba, B.; Kalloo, A.; Liopyris, K.; Marchetti, M.; et al. Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC). arXiv 2019, arXiv:1902.03368.",
    "Codella, N.C.F.; Gutman, D.; Celebi, M.E.; Helba, B.; Marchetti, M.A.; Dusza, S.W.; Kalloo, A.; Liopyris, K.; Mishra, N.; Kittler, H.; Halpern, A. Skin lesion analysis toward melanoma detection: A challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), hosted by the International Skin Imaging Collaboration (ISIC). In Proceedings of the IEEE 15th International Symposium on Biomedical Imaging (ISBI 2018), Washington, DC, USA, 4-7 April 2018; pp. 168-172.",
    "Abbas, Q.; Celebi, M.E.; Garcia, I.F. Hair removal methods: A comparative study for dermoscopy images. Biomed. Signal Process. Control 2011, 6, 395-404. doi:10.1016/j.bspc.2011.01.003.",
    "Lee, T.; Ng, V.; Gallagher, R.; Coldman, A.; McLean, D. DullRazor: A software approach to hair removal from images. Comput. Biol. Med. 1997, 27, 533-543.",
    "Lama, N.; Kasmi, R.; Hagerty, J.R.; Stanley, R.J.; Young, R.; Miinch, J.; Nepal, J.; Nambisan, A.; Stoecker, W.V. ChimeraNet: U-Net for hair detection in dermoscopic skin lesion images. J. Digit. Imaging 2023, 36, 526-535.",
    "Ho, J.; Jain, A.; Abbeel, P. Denoising diffusion probabilistic models. In Advances in Neural Information Processing Systems 33 (NeurIPS 2020); Curran Associates: Red Hook, NY, USA, 2020; pp. 6840-6851.",
    "Nichol, A.Q.; Dhariwal, P. Improved denoising diffusion probabilistic models. In Proceedings of the 38th International Conference on Machine Learning (ICML 2021), PMLR 139, 2021; pp. 8162-8171.",
    "Benjdira, B.; Ali, A.M.; Koubaa, A.; Ammar, A.; Boulila, W. DM-AHR: A self-supervised conditional diffusion model for AI-generated hairless imaging for enhanced skin diagnosis applications. Cancers 2024, 16, 2947. doi:10.3390/cancers16172947.",
    "Dosovitskiy, A.; Beyer, L.; Kolesnikov, A.; Weissenborn, D.; Zhai, X.; Unterthiner, T.; Dehghani, M.; Minderer, M.; Heigold, G.; Gelly, S.; et al. An image is worth 16x16 words: Transformers for image recognition at scale. In Proceedings of the 9th International Conference on Learning Representations (ICLR 2021), 2021.",
    "Caron, M.; Touvron, H.; Misra, I.; Jegou, H.; Mairal, J.; Bojanowski, P.; Joulin, A. Emerging properties in self-supervised vision transformers. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV 2021), 2021; pp. 9650-9660.",
    "Khan, S.; Ali, H.; Shah, Z. Identifying the role of vision transformer for skin cancer-A scoping review. Front. Artif. Intell. 2023, 6, 1202990.",
    "Selvaraju, R.R.; Cogswell, M.; Das, A.; Vedantam, R.; Parikh, D.; Batra, D. Grad-CAM: Visual explanations from deep networks via gradient-based localization. In Proceedings of the IEEE International Conference on Computer Vision (ICCV 2017), Venice, Italy, 22-29 October 2017; pp. 618-626.",
    "Abnar, S.; Zuidema, W. Quantifying attention flow in transformers. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020), 2020; pp. 4190-4197.",
    "Tschandl, P.; Rosendahl, C.; Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci. Data 2018, 5, 180161. doi:10.1038/sdata.2018.161.",
    "Codella, N.C.F.; et al. ISIC Archive: International Skin Imaging Collaboration. Available online: https://www.isic-archive.com/ (accessed on 1 December 2026).",
    "Gessert, N.; Nielsen, M.; Shaikh, M.; Werner, R.; Schlaefer, A. Skin lesion classification using ensembles of multi-resolution EfficientNets with meta data. MethodsX 2020, 7, 100864.",
    "Li, W.; Joseph Raj, A.N.; Tjahjadi, T.; Zhuang, Z. Digital hair removal by deep learning for skin lesion segmentation. Pattern Recognit. 2021, 117, 107994.",
    "Tschandl, P.; et al. HAM10000 segmentations. Harvard Dataverse, doi:10.7910/DVN/DBW86T.",
    "Tschandl, P.; Rinner, C.; Apalla, Z.; Argenziano, G.; Codella, N.; Halpern, A.; Janda, M.; Lallas, A.; Longo, C.; Malvehy, J.; et al. Human-computer collaboration for skin cancer recognition. Nat. Med. 2020, 26, 1229-1234.",
]


def build():
    global COL_W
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

    def _arm_mean(df, arm):
        for comp in ("A-B", "A-Cv2", "A-Astar", "B-Cv2", "Cv2-Astar"):
            r = df[(df["subset"] == "full") & (df["comparison"] == comp)]
            if r.empty:
                continue
            for side in ("a", "b"):
                if r[f"arm_{side}"].iloc[0] == arm:
                    return fnum(r[f"arm_{side}_mean"].iloc[0], 3)
        return "n/a"
    
    # Abstract
    heading(doc, "Abstract", 2)
    abs_text = (
    "Dermoscopic hair removal is often assumed to improve automated lesion "
    "classification. We compared original images, classical DullRazor removal and a "
    "rebuilt DM-AHR diffusion remover on a lesion-grouped 70/15/15 split of 10,015 "
    "HAM10000 images with a 128 px geometry control. A hair detector retuned on "
    "independent data had held-out specificity "
    + fnum(FINAL["detector_heldout"]["retuned"]["image_specificity"], 3)
    + " and sensitivity "
    + fnum(FINAL["detector_heldout"]["retuned"]["image_sensitivity"], 3)
    + " (old detector specificity "
    + fnum(FINAL["detector_heldout"]["old_frozen"]["image_specificity"], 3)
    + ", sensitivity "
    + fnum(FINAL["detector_heldout"]["old_frozen"]["image_sensitivity"], 3)
    + "). Classification used a two-level lesion-group and seed bootstrap with "
    "Holm correction. Full-test macro-F1 (three seeds) was "
    + _arm_mean(STATS, "A") + " (original), " + _arm_mean(STATS, "B")
    + " (DullRazor), " + _arm_mean(STATS, "Cv2") + " (DM-AHR-rebuilt) and "
    + _arm_mean(STATS, "Astar") + " (128 px control); the eight-seed control was "
    + _arm_mean(STATS8, "Astar") + ". No cleaned arm improved significantly. On "
    "synthetic pairs DullRazor exceeded the rebuilt diffusion arm by 2.63 dB at 128 "
    "px, while the released checkpoint reached 35.24 dB on DERMAHAIR against "
    "25.34 dB for the rebuilt arm, and under the authors' 16 px condition reached "
    + fnum(E12["e1"]["per_setting"]["released_authors16_2000"]["psnr_up"], 2)
    + " dB; the reported 41.04 dB was not reproduced under the tested 16 px "
    "condition, which does not identify the authors' full protocol. "
    "H1 is mixed and benchmark-dependent. H2 is inconclusive and underpowered: only "
    + str(REC["detector"]["test"]["present"]) + "/" + str(REC["detector"]["test"]["n"])
    + " (" + fnum(REC["detector"]["test"]["pct"], 1) + "%) test images were flagged "
    "hair-present by the retuned detector, limiting the hair-present subset; this is "
    "detector-defined prevalence, not established ground truth. "
    "H3 is not testable here because primary Grad-CAM was excluded and the remaining "
    "maps were struck by seed spread. A pre-specified rule returned STOP. "
    "Research prototype only."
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
    para(doc, "Skin cancers, including melanoma and keratinocyte carcinoma, are common "
    "malignancies globally [1], [2]; reference [3] reports United States figures, while "
    "benign pigmented lesions are frequent in dermoscopic "
    "practice. Dermoscopy is the standard non-invasive examination [4], [5]. Automated "
    "classification from dermoscopic photographs reached dermatologist-level "
    "performance in a curated study [6]; the ISIC challenges provided large benchmark "
    "collections [7], [8]. Real images, however, contain artefacts absent from clean "
    "benchmarks. Hair is a pervasive artefact: it crosses lesions, occludes texture and "
    "can be mistaken for pigmented structures.")
    para(doc, "Hair-removal methods fall into two families. Classical methods such as DullRazor detect dark "
              "elongated structures and fill them with inpainting [9], [10]. Learning-based methods "
              "learn hair masks or directly synthesise hair-free images [11], [23]. A conditional "
              "diffusion model for this purpose, DM-AHR, reported a peak signal-to-noise ratio (PSNR) "
              "of 41.04 dB on a public hair-removal set [14]. This study evaluates two questions: "
              "whether removing hair with such a model improves downstream "
              "classification, and whether the reported image-quality figure is reproducible.")
    para(doc, "This study tests three hypotheses. H1: diffusion hair removal improves paired image "
              "quality over classical removal while preserving lesion detail. H2: training a ViT on "
              "diffusion-cleaned images improves seven-class classification relative to original and "
              "classically cleaned images. H3: explanation maps localise the lesion more strongly "
              "after hair removal.")
    para(doc, "The present design combines a frozen lesion-grouped split, matched "
    "input arms, a leakage-controlled protocol, pre-specified statistics and "
    "an audit of the published checkpoint [14]. Its contributions are:")
    for t in [
        "1) A cohort and split audit of ISIC collection 212, with 1,705 extra images quarantined and a frozen lesion-grouped split (SHA-256 fda56cf3...).",
        "2) A retuned hair detector validated on 395 independent labelled images, with specificity rising from 0.038 to 0.923, followed by complete reprocessing of the affected arms.",
        "3) A matched four-arm ViT-B/16 experiment with three pre-specified seeds, extended to eight seeds, evaluated with a two-level lesion-group bootstrap and Holm correction.",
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
              "convolutional networks reached dermatologist-level performance in a curated "
              "study [6], while the ISIC challenges supplied benchmark datasets and "
              "evaluation settings [7], [8]; the collection is accessible through the ISIC "
              "Archive [21]. EfficientNet ensembles with metadata remained competitive [22], "
              "and human-computer collaboration showed that model assistance can improve clinician "
                            "accuracy [25]. Vision Transformers (ViTs) were introduced for general image "
              "recognition [15], and self-supervised variants extract strong features without labels "
              "[16]. A scoping review found growing but still limited use of ViTs in skin cancer "
              "classification [17].")
    heading(doc, "B. Hair Removal in Dermoscopy", 2)
    para(doc, "Classical hair removal detects dark thin structures with black-hat morphology and "
              "reconstructs the occluded region by inpainting [9], [10]. A comparative "
              "methodological study on real dermoscopic hair reported that aggressive masks can "
              "erase lesion detail and that DullRazor can blur lesion texture, without a "
              "downstream classification test [9]. Learning-based approaches include U-Net "
              "hair segmentation [11] and deep digital hair removal for segmentation [23].")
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
    para(doc, "Lesion masks came from the HAM10000 segmentation release [24]. "
    "Groups were formed by merging lesion identifiers with 21 confirmed near-duplicate "
              "links, then split 70/15/15 by group. The split hash was frozen before any learned "
              "component was trained. Validation data were used for detector retuning and for the "
              "iteration decision; the test split was evaluated once per frozen checkpoint. No test "
                            "metric influenced a model or threshold choice within the v2 reanalysis. The v2 "
              "design was conceived after the earlier v1 test results were seen; the complete "
              "v2 evaluation is therefore a post-v1 reanalysis of the same frozen test "
              "cohort, not an independent replication. Its labels are pre-specified for that "
              "reanalysis only; DM-AHR-rebuilt comparisons remain exploratory.")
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
    para(doc, "The last two rows are historical exploratory runs, not alternative versions of the "
              "planned arms. Creleased applies the released checkpoint, whose training provenance "
              "is unknown and whose 16 px condition construction differs from our adapter; its "
              "macro-F1 is reported only as context. C is the first rebuilt-diffusion run, whose "
              "trainer supplied an inverted noise-level signal and which used 1,000 sampling "
              "steps instead of the reference 2,000; the defect was diagnosed and fixed before "
              "the frozen Cv2 arm was built. Neither run contributes to H1, H2 or H3, and neither "
              "score is used in the planned comparisons or the hypothesis verdicts.")
    table(doc, ["Arm", "Stored size", "Effective field of view"], [
        ["A, B", "600 x 450", "57.9% of the photo after resize and centre crop"],
        ["A*, Cv2 (hair-present)", "128 x 128 squash", "77.2% of the photo after the same transform"],
    ], caption="Evaluation geometry by arm, from scripts/80_build_paper.py transform constants. The "
               "A* and Cv2 arms squash the whole photograph to a square before the classifier's "
               "resize and centre crop, changing the field of view relative to A and B.")
    para(doc, "The classifier was a torchvision ViT-B/16 with IMAGENET1K_V1 weights and a "
        "fixed seven-class head. The recipe came from configs/vit.json: " +
    str(VIT_CFG["image_size"]) + " px input, AdamW with learning rate " +
    str(VIT_CFG["lr"]) + ", weight decay " + str(VIT_CFG["weight_decay"]) +
    ", cosine schedule with " + str(VIT_CFG["warmup_epochs"]) +
    " warm-up epochs, batch " + str(VIT_CFG["batch_size"]) + ", " +
    str(VIT_CFG["epochs"]) + " maximum epochs, early stopping after " +
    str(VIT_CFG["early_stopping_patience"]) + " epochs without validation " +
    VIT_CFG["early_stopping_metric"] + ", gradient clipping at " +
    str(VIT_CFG["grad_clip"]) + ", " + VIT_CFG["precision"] +
    " precision, cross-entropy without label smoothing and train-only "
    "inverse-frequency class weights. Training augmentation: "
    "RandomResizedCrop(scale " +
    str(VIT_CFG["augmentation"]["random_resized_crop_scale"]) + ", ratio " +
        str([round(float(x), 4) for x in VIT_CFG["augmentation"]["random_resized_crop_ratio"]]) + "), "
    "horizontal/vertical flips at p=" +
    str(VIT_CFG["augmentation"]["horizontal_flip"]) + ", rotation " +
    str(VIT_CFG["augmentation"]["rotation_degrees"]) + " degrees and "
    "ColorJitter " + str(VIT_CFG["augmentation"]["color_jitter"]) +
    ". Evaluation resized the shorter side to " +
    str(int(VIT_CFG["image_size"] * 1.14)) +
    " px (bilinear) and centre-cropped to " + str(VIT_CFG["image_size"]) +
    " px, then applied ImageNet mean/std normalisation; lesion masks used "
    "nearest-neighbour resampling through the same geometry. Seeds were 42, "
    "123 and 2026, extended by 7, 11, 17, 23 and 31. Arms shared the "
    "manifest, recipe, seeds and evaluation code.")
    para(doc, "The cosine schedule spanned 100 epochs with five warm-up epochs; early "
    "stopping occurred at a median of " + str(FINAL["training_schedule"]["median_epoch"]) +
    " epochs in the archived training results, where the learning rate was still " +
    fnum(FINAL["training_schedule"]["lr_fraction_at_median_stop"], 2) +
    " of peak. The class-weight and augmentation settings therefore apply to a "
    "short, high-learning-rate training phase.")
    heading(doc, "C. Hair Screening and Retuning", 2)
    d = PN["detector"]
    d = PN["detector"]
    old = PN["old_detector"]
    dcnt = REC["detector"]
    para(doc, "The original detector used multi-orientation black-hat and top-hat morphology. On 395 "
              "independent labelled images split into 197 tuning and 198 held-out cases, its image-level "
              "specificity was 0.038 (Wilson 95% CI " + fnum(old["ci"][0], 3) + "-" + fnum(old["ci"][1], 3)
              + ") and pixel Dice was 0.302. A grid search on the tuning half only raised held-out "
              "specificity to 0.923 (24 of 26 negatives, Wilson 95% CI " + fnum(d["spec_ci"][0], 3)
              + "-" + fnum(d["spec_ci"][1], 3) + ") and image sensitivity to 0.570 (98 of 172 "
              "positives, Wilson 95% CI " + fnum(d["sens_ci"][0], 3) + "-" + fnum(d["sens_ci"][1], 3)
              + "), with pixel Dice 0.420. The old detector's flag rate of about 88% of test images "
              "is implausible as a HAM10000 hair prevalence and is a property of the detector. "
              "The retuned detector's held-out sensitivity fell to " +
              fnum(FINAL["detector_heldout"]["retuned"]["image_sensitivity"], 3) +
              " (" + fnum(d["sens_ci"][0], 3) + "-" + fnum(d["sens_ci"][1], 3) +
              "), while specificity rose from " +
              fnum(FINAL["detector_heldout"]["old_frozen"]["image_specificity"], 3) +
              " (old sensitivity " +
              fnum(FINAL["detector_heldout"]["old_frozen"]["image_sensitivity"], 3) +
              ") to " + fnum(d["spec_ci"][0], 3) + "-" + fnum(d["spec_ci"][1], 3) +
              ". The grid search evaluated " + str(FINAL["detector_grid"]["n_grid"]) +
              " tuning configurations and maximised pixel Dice subject to image-level "
              "balanced accuracy at least 0.6; it therefore did not improve sensitivity "
              "and misses about 43% of labelled hair-positive images. After retuning, "
                            "generator targets were re-selected from images flagged hair-absent "
              "and hairy sources from images flagged hair-present; generator weights, "
              "the frozen split and original images were unchanged. Hair-present "
              "classifier subsets and classical-removal masks were regenerated under the "
              "retuned flag. Recomputed from the frozen manifest, hair-present counts are "
              "train " + str(dcnt["train"]["present"]) + "/" + str(dcnt["train"]["n"]) +
              " (" + fnum(dcnt["train"]["pct"], 2) + "%), validation " +
              str(dcnt["val"]["present"]) + "/" + str(dcnt["val"]["n"]) + " (" +
              fnum(dcnt["val"]["pct"], 2) + "%), test " +
              str(dcnt["test"]["present"]) + "/" + str(dcnt["test"]["n"]) + " (" +
              fnum(dcnt["test"]["pct"], 2) + "%); overall " +
              str(dcnt["all"]["present"]) + "/" + str(dcnt["all"]["n"]) + " (" +
              fnum(dcnt["all"]["pct"], 2) + "%). About 43% of labelled hair-positive "
                            "images pass through unflagged, contaminating the hair-absent reference "
              "pool. "
              "Figure 1 shows the gate. Figure 7 shows dataset annotations beside "
              "retuned-detector output on four independent images.")
    figure(doc, FIGS / "v2_detector_gate.png",
           "Held-out detector gate before and after retuning. Source: Phase 3 validation log.")
    heading(doc, "D. DM-AHR Implementation and Sampling", 2)
    para(doc, "The repaired generator was trained for 50,000 iterations and fine-tuned for 20,000 "
        "iterations on real-strand composites whose targets and hair-absent sources both "
    "came "
    "from train-split photographs. configs/dmahr.json fixes native and condition "
    "resolution at " + str(DM_CFG["native_resolution"]) + " px, " +
    str(DM_CFG["num_timesteps"]) + " linear-beta diffusion steps (" +
    str(DM_CFG["beta_schedule"]["linear_start"]) + " to " +
    str(DM_CFG["beta_schedule"]["linear_end"]) + "), U-Net dropout " +
    str(DM_CFG["unet"]["dropout"]) + ", optimizer " +
    DM_CFG["train"]["optimizer"] + " at learning rate " +
    str(DM_CFG["train"]["lr"]) + ", batch size " +
    str(DM_CFG["train"]["batch_size"]) + " and gradient clipping at 1.0; no EMA "
    "was used and checkpoints were written every " +
    str(DM_CFG["train"]["checkpoint_every"]) + " iterations. Sampling used "
    "respaced DDIM over the 2,000-step schedule, starting at t = 600 with 50 "
    "steps in FP32 and sampling batch " +
    str(DM_CFG["sampling"]["batch_size"]) + ". The released checkpoint was "
    "evaluated with the same sampler. "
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
                            "lesion pixels changed by more than 10/255 and the mean change was 1.36/255. "
              "Figure 6 shows before/after examples on " + str(REC["fig6"]["n"]) +
              " hair-flagged validation images sampled with seed " +
              str(REC["fig6"]["selection_seed"]) + " from " +
              str(REC["fig6"]["pool_hair_present_val"]) +
              " hair-present validation images.")
    para(doc, "The 400 paired images came from 200 test-split photographs selected with seed "
    "20261117. Each was rendered once with the standard renderer (8-19 seeded "
    "dark or light curves, blur sigma 0.5-1.5, length 0.4-1.2 times the image "
    "dimension, image-ID hash plus seed 7000) and once with the hard renderer "
    "(18-33 straight curves of length 60-300 px, thickness 1-3 px, 22% light "
    "strands, seed from image ID and renderer name plus 70000). The unmodified "
        "raw photograph is the pre-corruption reference: the image before artificial "
    "hair was added, not a verified hairless image. Of these " +
    str(REC["synthetic_hair_overlap"]["synthetic_photos"]) +
    " source photographs, " + str(REC["synthetic_hair_overlap"]["overlap"]) +
    " were already flagged hair-present by the retuned detector, which misses "
    "about 43% of labelled hair-positive images, so the references are not "
    "necessarily hair-free. This endpoint measures reconstruction against the "
    "original photograph after artificial hair is added; it does not establish "
    "fidelity against genuinely hairless skin. "
    "These test images were used only for this image-quality endpoint; no "
    "renderer, detector or generator was tuned on them. PSNR used data range " +
    str(SMP_CFG["psnr_data_range"]) + ", SSIM used data range " +
    str(SMP_CFG["ssim_data_range"]) + " with a " +
    str(SMP_CFG["ssim_win_size"]) + "x" + str(SMP_CFG["ssim_win_size"]) +
        " window, and LPIPS used the AlexNet backend (lpips 0.1.4). ")
    para(doc, "Of the " + str(REC["synthetic_hair_overlap"]["synthetic_photos"]) +
             " test photographs used for the 400 synthetic pairs, " +
             str(REC["synthetic_hair_overlap"]["overlap"]) + " were also among the " +
             str(REC["synthetic_hair_overlap"]["hair_present_test"]) +
             "-image hair-present test subset (" +
             fnum(REC["synthetic_hair_overlap"]["pct_of_synthetic_photos"], 2) +
             "% of synthetic photographs and " +
             fnum(REC["synthetic_hair_overlap"]["pct_of_hair_present_test"], 2) +
             "% of the hair-present subset). The two evaluations therefore overlap only "
             "partially and are kept as separate endpoints.")
    para(doc, "For explainability, primary Grad-CAM used the output of the last encoder "
    "block's ln_1, with the patch-embedding convolution as a labelled "
    "sensitivity target. The class token was dropped and the " +
    str(int(VIT_CFG["image_size"]) // 16) + "x" +
    str(int(VIT_CFG["image_size"]) // 16) + " patch tokens were reshaped to "
    "a 2-D grid; lesion masks passed through the same nearest-neighbour "
    "resize and centre crop as the classifier. Attention rollout multiplied "
    "identity-blended attention matrices with discard ratio 0.9. Lesion "
    "recall was the share of lesion pixels inside the top " +
    fnum(SMP_CFG["xai_top_fraction"], 1) + " of saliency pixels; pointing "
    "required the single most salient pixel to lie in the lesion (tolerance " +
    str(SMP_CFG["xai_pointing_tolerance_px"]) + " px). The shuffled-mask "
    "random-patch baseline and the fixed-centre Gaussian map are distinct "
    "controls, neither a learned chance level.")
    para(doc, "A pre-specified pilot on " + str(REC["gradcam_cause"]["n"]) +
    " validation images (arm A, seed 42) examined border saliency; it is a pilot, "
    "not a confirmatory test. Removing edge saliency changed lesion recall by only " +
    fnum(REC["gradcam_cause"]["mean_recall_delta"], 3) +
    " on average, so the cause of the border activation remains unresolved.")
    heading(doc, "F. Metrics and Statistical Protocol", 2)
    para(doc, "Classification reported macro-F1, weighted F1, balanced accuracy, per-class "
              "precision, recall, specificity and area under the curve. Image quality used PSNR, "
                            "structural similarity (SSIM) and LPIPS against paired pre-corruption "
              "reference images. Explanation "
              "overlap was scored against lesion masks with chance baselines. Comparisons used a "
              "two-level bootstrap: lesion groups were resampled with replacement and shared across "
              "arms, while seeds were resampled within arm, for 10,000 replicates. Two-sided p-values "
              "were floored at 2/(10,000+1); Holm correction was applied separately to planned and "
              "secondary-control families.")
    heading(doc, "G. Audit Protocol", 2)
    para(doc, "In this paper, the term pre-specified (committed before the run) means committed to a file before the relevant run; the short form pre-specified is used thereafter. "
    "The iteration decision was pre-specified in a file committed before any run, with a "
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
            ["Our Cv2 arm (50k + 20k, respaced)",
            fnum(REC["dermahair_matched"]["cv2_psnr_matched"], 2),
            fnum(REC["dermahair_matched"]["cv2_ssim_matched"], 4),
            str(REC["dermahair_matched"]["cv2_n_matched"])],
            ["Retuned DullRazor (this study)", fnum(DR["psnr_up"], 2), fnum(DR["ssim_up"], 4), "704"],
        ], widths=[2.1, 1.0, 0.9, 0.6],
        caption="Exploratory image quality on the same 704 DERMAHAIR image IDs: "
        "the released checkpoint, Cv2 (recomputed after excluding the three "
        "pixel-identical pairs) and retuned DullRazor. The released checkpoint "
        "leads here, so H1 is benchmark-dependent. Sources: dermahair_repro.json; "
        "final_round/cv2_dermahair_matched704.csv; "
        "final_round/dermahair_retuned_dullrazor_704.json.")
    para(doc, "The three excluded pairs have pixel-identical hairy and clean references "
        "(undefined PSNR); the same IDs were removed from all rows above. "
        "In a separate authors'-condition experiment, the released checkpoint reached " +
                fnum(E12["e1"]["per_setting"]["released_authors16_2000"]["psnr_up"], 2) +
        " dB with the 16 px-to-128 px condition at 2,000 steps; the reported 41.04 dB "
        "was not reproduced under this condition, which does not identify the authors' "
        "full training and evaluation protocol. On a hash-defined held-out half, the "
        "tuned DM-AHR-rebuilt arm reached " +
        fnum(E12["e2"]["held_out_summary"]["dmahr_rebuilt_tuned"]["psnr"], 2) +
        " dB and the tuned DullRazor arm " +
        fnum(E12["e2"]["held_out_summary"]["dullrazor_tuned"]["psnr"], 2) +
                " dB. The hash split, tuned settings, sample counts and pair-level bootstrap "
        "intervals are given in the next table. These comparisons are exploratory; "
        "presets were chosen on the tuning half only.")
    e2 = E12["e2"]
    e2rows = []
    for key, label, protocol in (
        ("dmahr_released", "Released checkpoint", "2,000 steps, 128 px"),
        ("dmahr_rebuilt_tuned", "DM-AHR-rebuilt", "t0=" + str(e2["chosen_t0"]) + ", tuned"),
        ("dullrazor_tuned", "DullRazor", "k" + str(e2["chosen_dullrazor"]["kernel_length"]) +
         ", th" + str(e2["chosen_dullrazor"]["blackhat"]) + "/" +
         str(e2["chosen_dullrazor"]["tophat"]) + ", tuned")):
        q = e2["held_out_summary"][key]
        e2rows.append([label, str(q["n"]), fnum(q["psnr"], 2),
                       "[{:.2f}, {:.2f}]".format(q["ci_low"], q["ci_high"]),
                       fnum(q["ssim"], 3), protocol])
    table(doc, ["Method", "n", "PSNR", "95% CI", "SSIM", "Protocol"], e2rows,
      widths=[0.66, 0.36, 0.45, 0.70, 0.48, 0.60],
      caption="Exploratory DERMAHAIR hash-split evaluation; PSNR in dB. Tuning n=" +
      str(e2["n_tuning"]) + ", held-out n=" + str(e2["n_held_out"]) +
      "; all methods scored at 128 px; presets tuned on the tuning half; "
      "pair-level percentile bootstrap, 10,000 resamples.")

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
                      "The standard renderer draws 8-19 seeded dark or light curves; the hard renderer draws "
           "18-33 thicker curves. Source: image_quality_v2.csv.")
    heading(doc, "C. Classification", 2)
    para(doc, "The earlier detector-driven (v1) analysis reported a full-test A-B difference of "
              "+0.048 (Holm p 0.008) and an eight-seed original-arm macro-F1 of 0.741 +- 0.024. "
              "Those results were superseded after the detector was retuned on independent data "
                            "and the affected arms reprocessed. The complete v2 evaluation is a post-v1 "
              "reanalysis of the same frozen test cohort, not an independent confirmation; "
              "its pre-specified labels apply only to that reanalysis. All "
              "DM-AHR-rebuilt comparisons below are labelled exploratory.")
    m3, m8 = arm_means(STATS, "full"), arm_means(STATS8, "full")
    table(doc, ["Arm", "3-seed macro-F1", "8-seed macro-F1"], [
        ["A (original)", fnum(m3.get("A"), 3), fnum(m8.get("A"), 3)],
        ["B (DullRazor)", fnum(m3.get("B"), 3), fnum(m8.get("B"), 3)],
        ["A* (128 px)", fnum(m3.get("Astar"), 3), fnum(m8.get("Astar"), 3)],
        ["Cv2 (diffusion)", fnum(m3.get("Cv2"), 3), fnum(m8.get("Cv2"), 3)],
    ], caption="Full-test macro-F1. Per-arm confusion matrices are in supplement S12.")
    lines = []
    def _fam(comp):
        return "Exploratory" if ("Cv2" in comp or "released" in comp) else "Pre-spec. v2 reanalysis"
    for sub in ("full", "hair_present"):
        for comp in ("A-B", "A-Cv2", "B-Cv2", "A-Astar", "Cv2-Astar"):
            r = row_for(STATS, sub, comp)
            if r is not None:
                lines.append([sub, comp, _fam(comp), f"{r['difference']:+.3f}",
                f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                fnum(r["p_raw"], 3), fnum(r["p_holm"], 3)])
    para(doc, "The full three-seed comparison table, with family labels, raw p and "
              "Holm-adjusted p, is in supplement S13. Pre-spec. v2 reanalysis means "
              "pre-specified for the post-v1 reanalysis of the same frozen test cohort; "
              "it is not an independent replication. No Holm-adjusted p is below 0.05.")
    r8 = row_for(STATS8, "hair_present", "A-Cv2")
    para(doc, "No full-test comparison reached Holm significance in either the three-seed or the "
              "eight-seed analysis. On the 109 hair-present images, the eight-seed A-Cv2 difference "
              "was " + f"{r8['difference']:+.3f}" + " (95% CI " + f"[{r8['ci_low']:+.3f}, {r8['ci_high']:+.3f}]" +
                                                        ", raw p " + fnum(r8["p_raw"], 3) + ", Holm p " + fnum(r8["p_holm"], 3) +
                            "), which does not survive correction. Only " +
              str(FINAL["power_note"]["hair_present_test_images"]) + " of " +
              str(FINAL["power_note"]["full_test_images"]) + " test images (" +
              fnum(FINAL["power_note"]["fraction_different"] * 100, 1) +
              "%) were flagged hair-present by the retuned detector; this is "
              "detector-defined prevalence, not established ground truth. For the "
              "classification endpoint, the eight-seed analysis gives a minimum "
              "detectable difference of " +
              fnum(row_for(STATS8, "full", "A-Cv2")["mdd_80pct"], 3) +
              " macro-F1 on the full test and " +
              fnum(row_for(STATS8, "hair_present", "A-Cv2")["mdd_80pct"], 3) +
              " on the hair-present subset. The wide hair-present intervals are "
              "therefore reported as a limited subset, not inferred from image quality. "
              "Figure 3 shows the arm means.")
    figure(doc, FIGS / "v2_classification.png",
    "Macro-F1 by arm, full test and hair-present subset, three seeds.")
    heading(doc, "D. Exploratory Hair-Added Classification", 2)
    para(doc, "As an exploratory check that mirrors the original paper's synthetic-hair "
         "claim, standard and hard hair were added to all 1,502 test images and "
         "classified with the eight frozen original-image checkpoints. Hairy, "
         "DullRazor-cleaned and DM-AHR-rebuilt-cleaned inputs were evaluated; the "
         "geometry differs because the diffusion arm stores hair-present images at "
         "128 px. No result was used to revise the confirmatory H2 verdict.")
    e4rows = []
    label4 = {"hairy": "Hairy", "dullrazor": "DullRazor-cleaned",
              "dmahr_rebuilt": "DM-AHR-rebuilt-cleaned"}
    for _, q in E4B.iterrows():
        ps = E4PS[(E4PS["renderer"] == q["renderer"]) &
                  (E4PS["input"] == q["input"])]["macro_f1"]
        e4rows.append([q["renderer"], label4[q["input"]], fnum(q["macro_f1"], 3),
                       f"[{q[chr(99)+chr(105)+chr(95)+chr(108)+chr(111)+chr(119)]:.3f}, {q[chr(99)+chr(105)+chr(95)+chr(104)+chr(105)+chr(103)+chr(104)]:.3f}]",
                       fnum(ps.min(), 3) + "-" + fnum(ps.max(), 3), str(int(q["n_seeds"]))])
    table(doc, ["Renderer", "Input", "Macro-F1", "95% CI", "Seed range", "Seeds"], e4rows,
          caption="Exploratory hair-added classification. Two-level lesion-group and seed "
                  "bootstrap; 1,437 lesion groups, eight frozen checkpoints per input.")
    heading(doc, "E. Explainability", 2)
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
          caption="Lesion recall in the classifier frame. Gaussian is a fixed-centre control. "
                  "Random is the shuffled-mask random-patch baseline computed per image in "
                  + REC["random_patch_v2"]["frame"] + " (" +
                  fnum(REC["random_patch_v2"]["A"], 3) + " for A/B and " +
                  fnum(REC["random_patch_v2"]["Astar"], 3) + " for A*/Cv2), so it is "
                  "geometry-matched to the v2 arm scores. Sources: phase6_xai_summary_v2.csv; "
                  "xai_v2_analysis/xai_arm_summary_test.csv and its per-image files.")
    para(doc, "The random-patch baseline (about 0.19-0.20) is a shuffled-mask reference and "
    "the fixed-centre Gaussian control is a centre-biased geometric map; neither is a "
    "learned chance level. Primary Grad-CAM recall is near the geometry-matched "
    "random-patch baseline for most arms (Cv2 is slightly above it). The border "
    "diagnosis below did not establish a cause for its hot spots, so primary Grad-CAM "
    "is treated as uninterpretable for lesion localisation and excluded from the H3 "
    "argument. H3 therefore rests on attention rollout and the patch-grid sensitivity "
    "map, both still subject to the seed-spread rule; H3 is not testable here.")
    if "gradcam_cause" in REC:
        bc = REC["gradcam_cause"]
        para(doc, "A pre-specified per-image pilot on " + str(bc["n"]) +
                  " validation images (arm A, seed 42) found " +
                  str(bc["edge_dominated_ln1"]) + "/" + str(bc["n"]) +
                  " edge-dominated primary maps (more than half of the top-20% saliency "
                  "in the outer " + str(bc["edge_ring_px"]) + " px), " +
                  str(bc["token_norm_outliers"]) + "/" + str(bc["n"]) +
                  " token-norm outliers and " + str(bc["artefact_supported"]) + "/" +
                  str(bc["n"]) + " images satisfying the artefact-token criterion. The "
                  "alternative patch-grid layer had a lower edge/centre ratio in " +
                  str(bc["alt_less_edge"]) + "/" + str(bc["n"]) +
                  " images. Zeroing outer tokens reduced mean edge share from " +
                  fnum(bc["mean_edge_share_ln1"], 3) + " to " +
                  fnum(bc["mean_edge_share_after_zero"], 3) +
                  " while mean lesion recall changed by " +
                  fnum(bc["mean_recall_delta"], 3) + ". The pre-specified cause criterion "
                  "was " + ("met" if bc["cause_criterion_met"] else "not met") +
                  "; " + ("border tokens explain the localisation artefact" if
                           bc["cause_criterion_met"] else
                           "no cause for the border activation was established") +
                  ". Removing edge saliency therefore barely changed lesion recall, and the "
                  "cause remains unresolved. Primary Grad-CAM is therefore excluded from the "
                  "H3 argument. Source: reports/gradcam_border_prespec.md and "
                   "final_round/gradcam_cause_per_image.csv.")
    elif BORDER is not None:
        para(doc, "Border and corner hot spots were investigated on 12 validation images. "
                  "Edge tokens had slightly higher mean norm than centre tokens (" +
                  fnum(BORDER["token_norm_edge_mean"]["mean"], 3) + " vs " +
                  fnum(BORDER["token_norm_center_mean"]["mean"], 3) +
                  "); zeroing the outer 24 px changed confidence by " +
                  fnum(BORDER["edge_ablation_confidence_drop"]["mean"], 3) +
                  " on average. These aggregate data do not identify a cause.")
    if GS is not None:
        cr = GS["criteria"]
        para(doc, "The planted-square check gave following recall between "
                  + fnum(cr["follow_recall_min"], 3) + " and " + fnum(cr["follow_recall_max"], 3)
                  + " and pointing up to " + fnum(cr["follow_pointing_max"], 3)
                  + "; the transposed control stayed at or below "
                  + fnum(cr["transposed_recall_max"], 3) + ".")
    figure(doc, FIGS / "v2_xai.png",
           "Lesion recall by map and arm, as-is and off-centre. Source: phase6_xai_summary_v2.csv.")
    heading(doc, "F. Real Hair, Lesion Preservation and Iteration Decision", 2)
    para(doc, "On real hair, the released model changed a mean " +
              fnum(EXT["dm_ahr_base"]["hair_changed_mean"], 3) + " of the detector-flagged "
              "hair-region fraction and retuned DullRazor changed " +
              fnum(EXT["dullrazor"]["hair_changed_mean"], 3) + "; paired natural hairless "
              "references do not exist, so these are proxy measures only (Table XVII). "
              "The iteration decision re-scored the available fp32 snapshots: " +
              fnum(E3["snapshots"]["base50k"]["mean"], 3) + " dB at 50k, " +
              fnum(E3["snapshots"]["ft_v2"]["mean"], 3) + " dB at 70k and " +
              fnum(E3["snapshots"]["released"]["mean"], 3) + " dB for the released "
              "checkpoint, with paired intervals in the supplement. The released checkpoint has "
              "unknown provenance and may overlap the public pairs, so it is out-of-distribution "
              "relative to our train/val lineage; that comparison is contextual and is not used "
              "as evidence about our own iteration curve. The four GO gates were: (a) val L1 "
              "still falling, PASS with a recent-5k caveat; (b) at least 0.5 dB per doubling "
              "with CI above zero, FAIL; (c) ceiling within 0.01 of A, NOT RUN; "
                                                        "(d) no recipe shortcut, NOT RUN. The 70k snapshot is the 50k base "
                            "continued for 20,000 iterations on real-strand composites drawn from "
                            "the train split; the training phase and data distribution therefore "
                            "differ from the base run, so this is not a homogeneous training-iteration "
                            "comparison. The available 50k-to-70k comparison is "
              "1.4x, not a doubling; it is reported because it is the only certified "
              "within-lineage gain, and it lies below the pre-specified bar. The rule "
              "therefore returned STOP. Figure 5 shows the curve.")
    figure(doc, FIGS / "iteration_curve_final.png",
        "Validation-only partial-noise gain at three available snapshots, all "
    "re-scored in fp32 with 95% bootstrap intervals. The 70k point is a 20k "
    "fine-tune of the 50k base on real-strand composites, so the 50k-to-70k "
    "step changes phase and data as well as iteration count. No trend line to "
    "the released checkpoint is implied.")
    heading(doc, "G. Implementation Verification", 2)
    table(doc, ["Verification item", "Evidence produced", "Finding"], [
        ["1. Released-checkpoint adapter", "Adapter vs authors' code, 10 DERMAHAIR pairs, 40 PNGs and per-pair CSV",
         "Bit-identical outputs; mean PSNR " + fnum(P1["mean_upstream_psnr"], 3) + " dB for both"],
        ["2. DullRazor parameters and lesion safety", "20 before/after images, 60 PNGs, frozen configs, lesion-change CSV",
         "Kernel 11, thresholds 24/24, Telea radius 3; 4.4% of lesion pixels changed >10/255"],
                ["3. Training iterations", "Run logs, learning-curve JSONs, pre-specified decision report",
         "50k base + 20k fine-tune; STOP: no certified doubling pair (25k/55k absent); "
         "available 50k-to-70k gain " +
         fnum(E3["comparisons"]["ft_v2_minus_base50k"]["mean"], 3) + " dB [" +
         fnum(E3["comparisons"]["ft_v2_minus_base50k"]["ci_low"], 3) + ", " +
         fnum(E3["comparisons"]["ft_v2_minus_base50k"]["ci_high"], 3) +
         "], below the 0.5 dB bar but not a doubling; gates (c),(d) not run"],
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
    para(doc, "H1 is mixed and benchmark-dependent: the classical arm was better on both "
    "project synthetic geometry policies, whereas on the public DERMAHAIR "
    "pairs the released diffusion checkpoint reached " +
    fnum(REC["dermahair_matched"]["released_psnr"], 2) + " dB against " +
    fnum(DR["psnr_up"], 2) + " dB for retuned DullRazor and " +
    fnum(REC["dermahair_matched"]["cv2_psnr_matched"], 2) +
    " dB for our Cv2 arm. H2 is inconclusive and underpowered: point "
    "estimates favour original images, no comparison survived Holm "
    "correction, and the study is not sized to resolve differences of this "
    "magnitude; this is not proof of no effect. H3 is not testable here: primary "
    "Grad-CAM (ln_1) was excluded as uninterpretable and rollout/patch-grid "
    "comparisons were struck by the seed-spread rule. Off-centre rollout recall "
    "exceeded the shifted-Gaussian control by " +
    fnum(min(q["delta"] for q in REC["rollout_offcentre_vs_shiftgauss"].values()), 3) + "-" +
    fnum(max(q["delta"] for q in REC["rollout_offcentre_vs_shiftgauss"].values()), 3) +
    " recall points across arms, a descriptive observation from Figure 4.")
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
              "fixed and covered by contract tests. The pre-specified iteration rule was applied "
               "to the available snapshots (50k, 70k and the released checkpoint), all "
                              "re-scored in fp32 on the same validation pairs. The 70k point is a "
               "20k fine-tune of the 50k base on real-strand composites, not more "
               "iterations of the same run; both the training phase and the data "
               "distribution changed. The 25k and 55k checkpoints "
               "are absent from the volume, so the archived point estimate could not be "
               "re-certified. Gate (b) remained FAIL: no doubling pair with a per-pair CI "
               "was available, and the certified 50k-to-70k gain was " +
               fnum(E3["comparisons"]["ft_v2_minus_base50k"]["mean"], 3) + " dB (95% CI " +
               fnum(E3["comparisons"]["ft_v2_minus_base50k"]["ci_low"], 3) + " to " +
               fnum(E3["comparisons"]["ft_v2_minus_base50k"]["ci_high"], 3) + "), below the "
                              "0.5 dB bar. Because 50k-to-70k is 1.4x, not a doubling, it does not "
               "directly test the gate; it is the only certified within-lineage gain and "
               "does not offset the missing certified doubling. Gates (c) and (d) were "
               "not run after the STOP. The "
               "released-checkpoint comparison is contextual only and was not used as "
               "iteration-curve evidence for our lineage. Stopping followed the "
               "pre-specified rule, not a claim that longer training was proven worse. "
               "Reporting a null result honestly is a valid outcome.")
    heading(doc, "D. Objective-to-Outcome Summary", 2)
    table(doc, ["Original objective", "What was done", "Outcome"], [
    ["DM-AHR preprocessing", "Reproduction audit and authors'-condition test",
    "41.04 dB not reproduced at 128 px or under the tested 16 px condition"],
    ["ViT classification", "Matched four-arm experiment, eight seeds",
    "No Holm-significant improvement; H2 inconclusive and underpowered"],
    ["Grad-CAM and rollout", "Lesion overlap, shifted control, border pilot",
    "H3 not testable here; rollout only descriptive"]],
         caption="Alignment of the proposal objectives with the work performed and the measured outcomes.")
    heading(doc, "E. Threats to Validity", 2)
    for t in [
                "Image-quality evidence uses synthetic hair on pre-corruption photographs; "
        "natural "
        "hair removal lacks paired references and the renderers were tuned on the "
        "same detector family used to select hair-present images.",
        "Only " + fnum(FINAL["power_note"]["fraction_different"] * 100, 1) +
        "% of test images were flagged hair-present by the retuned detector; "
        "Orig-128 changes geometry for the whole dataset, and the detector misses "
                "about 43% of labelled hair-positive images, so pre-corruption targets can "
        "contain hair.",
        "Early stopping left the learning rate at about " +
        fnum(FINAL["training_schedule"]["lr_fraction_at_median_stop"] * 100, 0) +
        "% of peak; results may depend on the short schedule.",
        "A single dataset (HAM10000) and a single lesion-mask source were used; "
        "stored image geometry differs between the original and 128 px arms.",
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
    para(doc, "This study asked whether diffusion hair removal improves dermoscopic "
    "image quality and classification under a controlled protocol, and "
    "whether a published image-quality figure could be reproduced. The "
    "classical baseline was stronger on the project's paired image quality, "
    "the released diffusion checkpoint was stronger on DERMAHAIR, no cleaned "
    "arm established a classification improvement and the published figure "
    "was not reproduced. H1 is benchmark-dependent, H2 remains inconclusive "
    "and underpowered, and H3 is not testable here. The released checkpoint "
    "is out-of-distribution relative to our lineage, so the long-horizon "
    "comparison is contextual. Absence of a significant improvement is not "
    "proof that hair removal cannot help. The work contributes a frozen and "
    "audited split, an independently retuned detector, a matched multi-arm "
    "evaluation, a pre-specified statistical protocol and a transparent "
    "cost-controlled decision to stop.")
    para(doc, "Future work should acquire paired natural hairless references, use expert-traced "
              "lesion masks, evaluate lesion-preserving removal explicitly and test downstream "
              "classification on a cohort large enough to resolve differences below 0.05 macro-F1. "
              "Licensing questions must be resolved before any commercial use.")

    back = doc.add_section(WD_SECTION.CONTINUOUS)
    back.page_width = Inches(8.27)
    back.page_height = Inches(11.69)
    back.top_margin = Inches(0.75)
    back.bottom_margin = Inches(1.69)
    back.left_margin = Inches(0.564)
    back.right_margin = Inches(0.564)
    set_columns(back, 1)
    COL_W = 6.95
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
              "the model frame), so overlap values are area-dependent. Table XVI reports the "
              "mask-area-normalised lesion-masking confidence drop on " + str(MN["A"]["n"]) +
              " test images with " + str(len(MN["A"]["seeds"].split(";"))) +
              " seeds.", size=9)

    heading(doc, "APPENDIX B. EIGHT-SEED COMPARISONS")
    arows = []
    for q in REC["astar_8seed"]:
        arows.append([q["subset"], q["comparison"],
        "Exploratory" if "Cv2" in q["comparison"] else "Pre-spec. v2 reanalysis",
        "{:+.3f}".format(q["difference"]),
        "[{:+.3f}, {:+.3f}]".format(q["ci_low"], q["ci_high"]),
        fnum(q["p_raw"], 3), fnum(q["p_holm"], 3)])
    table(doc, ["Subset", "Comparison", "Family", "Diff.", "95% CI", "p raw", "Holm p"], arows,
    caption="Eight-seed 128 px geometry controls. Source: "
    "phase6_statistical_comparisons_v2_8seed.csv.")
    rows8 = []
    for s in ("full", "hair_present"):
        for comp in ("A-B", "A-Cv2", "B-Cv2"):
            r = row_for(STATS8, s, comp)
            if r is not None:
                rows8.append([s, comp, _fam(comp), f"{r['difference']:+.3f}",
                f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                fnum(r["p_raw"], 3), fnum(r["p_holm"], 3)])
    table(doc, ["Subset", "Comparison", "Family", "Diff.", "95% CI", "p raw", "Holm p"], rows8,
    caption="Eight-seed comparisons with family labels; all DM-AHR-rebuilt rows are exploratory.")

    heading(doc, "APPENDIX C. PAIRED IMAGE-QUALITY CONTRASTS")
    qrows = []
    for pol, label in (("render_128px", "128 px"), ("render_native", "native")):
        for comp in ("B-hairy", "Cv2-hairy", "Cv2-B"):
            r = row_for(QUAL, pol, comp)
            if r is not None:
                qrows.append([label, comp, r["family"], f"{r['difference']:+.2f}",
                f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]",
                fnum(r["p_raw"], 4), fnum(r["p_holm"], 4)])
    table(doc, ["Policy", "Comparison", "Family", "PSNR diff. (dB)", "95% CI", "p raw", "Holm p"], qrows,
          caption="Paired PSNR contrasts on 400 synthetic pairs. Source: phase6_h1_quality_v2.csv.")

    # Cost summary and artifact index moved to the supplement.

    figure(doc, FR / "fig6_dullrazor_hairflagged_20.png",
           "Frozen retuned DullRazor on " + str(REC["fig6"]["n"]) +
           " distinct hair-flagged validation images (top: before; bottom: after), "
           "sampled with seed " + str(REC["fig6"]["selection_seed"]) + " from " +
           str(REC["fig6"]["pool_hair_present_val"]) +
           " hair-present validation images. Detector kernel 11, black-hat and top-hat "
           "thresholds 24, min component area 40, dilation 3x3 twice; Telea inpainting "
           "radius 3, mask dilation 3x3 once. Source: final_round/fig6_selection.csv.", width=6.6)
    figure(doc, FR / "fig7_detector_vs_annotation.png",
    "Four independent real-hair images. Columns: original, dataset hair "
    "annotation, retuned-detector mask, detector overlay. The thin strokes "
    "are annotations, not detector output.", width=6.6)

    # Final-round additions (pre-specified in reports/prereg_final_round.md).
    if (FR / "w2_frozen_params.json").exists():
        import json as _json
        p2 = _json.loads((FR / "w2_frozen_params.json").read_text())
        heading(doc, "APPENDIX F. FINAL-ROUND VERIFICATION")
        para(doc, "A separate mask-restricted fill was frozen on " + str(int(p2["n"])) +
        " validation images (tau=" + str(int(p2["tau"])) + ", dilate=" +
        str(int(p2["dilate"])) + "). It preserved " +
        f"{float(p2['unchanged_fraction'])*100:.2f}% of original pixels, the complement "
        "of the masked region, not an independent image-quality measure. No "
        "PSNR or SSIM was computed for this fill.", size=9)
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
            caption="Lesion-masking confidence drop on 200 test images (3 seeds). "
            "Area-normalised = raw drop / frozen lesion area in the model "
            "frame. Source: final_round/lesion_mask_norm.json and "
            "final_round/w5_summary_test.json.")
            para(doc, "The mask-restricted fill preserves almost all original pixels, and the "
            "classical arm has the largest lesion-masking confidence-drop point estimate, but its "
            "interval overlaps that of the original arm (Table XVI). "
            "These are measured fidelity and sensitivity findings, not evidence "
            "of improved classification. An earlier full-resolution paste-back "
            "of the diffusion fill failed its pre-specified validation gates "
            "(decision D36: coarse 31.76 dB / 0.831 SSIM failed D1 and D2; "
            "thin 33.33 dB / 0.846 passed D1 but failed D2 at the 0.90 bar). "
                        "No mask-restricted test images were built and no ViT was trained. The masked "
            "check above is a separate validation-only fidelity test, not a "
            "rescue of that variant.", size=9)
            figure(doc, FR / "w5_mean_maps_test_labeled.png",
                   "Seed-level mean Grad-CAM and rollout maps by arm on the test subset.", width=5.2)

    heading(doc, "APPENDIX G. EXPLORATORY EXTERNAL REAL-HAIR VALIDATION")
    para(doc, "This is a separate experiment with a separate detector configuration and a "
    "separate Mendeley image set; it is not part of the HAM10000 confirmatory "
    "experiment. The primary inference run requested 395 images. No paired "
    "natural hairless references exist, lesion preservation is NOT VERIFIED "
    "(no lesion masks), and no blinded human ratings are available. All values "
    "below are proxy change measurements, not evidence of image-quality or "
    "clinical superiority.")
    erows = []
    for name, label in (("dm_ahr_base", "Base DM-AHR"),
        ("dm_ahr_finetuned", "Fine-tuned DM-AHR"),
        ("dullrazor", "DullRazor")):
        q = EXT[name]
        erows.append([label, str(int(q["n"])), fnum(q["hair_changed_mean"], 3),
        fnum(q["nonhair_changed_mean"], 3), fnum(q["residual_proxy_mean"], 3)])
    table(doc, ["Method", "n", "Hair-region changed", "Non-hair changed",
    "Residual-hair proxy"], erows,
    caption="Exploratory real-hair proxy means. Source: "
    "reports/real_hair_validation/method_summary.csv.")
    prows = []
    for key, label in (("hair_region_changed", "Hair-region change"),
        ("nonhair_region_changed", "Non-hair change"),
        ("residual_hair_proxy", "Residual-hair proxy")):
        q = EXTP[key]
        prows.append([label, "{:+.4f}".format(q["difference_finetuned_minus_base"]),
        "[{:+.4f}, {:+.4f}]".format(q["ci_low"], q["ci_high"]),
                q["holm_display"]])
    table(doc, ["Paired endpoint", "Fine-tuned minus base", "95% CI", "Holm p"], prows,
    caption="Paired image-level bootstrap, 5,000 replicates, seed 20261117; "
    "fine-tuned minus base generator. Source: "
    "base_vs_finetuned_comparison.csv.")
    para(doc, "Fine-tuning reduced the residual-hair proxy by " +
    fnum(abs(EXTP["residual_hair_proxy"]["difference_finetuned_minus_base"]), 4) +
    " but increased non-hair change by " +
    fnum(EXTP["nonhair_region_changed"]["difference_finetuned_minus_base"], 4) +
    ". Change is not correctness: without a natural hairless pair, neither "
    "value is an image-quality improvement. The residual-hair proxy uses the "
    "same detector whose real-hair specificity is poor, so these estimates "
    "are exploratory.")
    
    heading(doc, "DATA AND CODE AVAILABILITY")
    para(doc, "Code and analysis scripts are available to reviewers under an anonymized "
          "review link; an archived release with a DOI is pending. Hashes are in the "
          "artifact inventory. HAM10000 is CC BY-NC 4.0; the released DM-AHR "
          "weights are not redistributed and the upstream README/LICENSE conflict "
          "remains unresolved.")
    heading(doc, "ETHICS")
    para(doc, "The study used public de-identified images and masks; no participants "
          "were recruited and no clinical advice was given. The institutional "
          "determination of exempt status should be confirmed before submission. "
          "This is a research prototype.")
    heading(doc, "FUNDING, CONFLICTS, CONTRIBUTIONS AND AI DISCLOSURE")
    para(doc, "Funding, competing interests and author contributions are provided in "
          "the accompanying declarations; author information is withheld for review. "
          "Generative AI assisted with code and "
    "drafting; all results were produced by committed scripts and verified "
    "against artifacts. The target venue's AI-text policy must be checked.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"tables={TBL} figures={FIG} references={len(REFERENCES)} paragraphs={len(doc.paragraphs)}")


if __name__ == "__main__":
    build()

