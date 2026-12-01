"""Page-by-page PDF quality control for the revised paper."""
import json
import re
from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "artifacts/reports/Full_Research_Paper.pdf"
OUT = ROOT / "artifacts/reports/qc_pages"
OUT.mkdir(parents=True, exist_ok=True)
doc = fitz.open(PDF)
report = {"pages": doc.page_count, "page_text": [], "issues": []}

checks = {
    "stop_reason_table": r"no certified doubling pair \(25k/55k absent\)",
    "no_725k_stop": r"STOP because a ~725k",
    "h1_mixed": r"H1 is mixed and benchmark-dependent",
    "h2_underpowered": r"H2 is inconclusive and underpowered",
    "h3_not_testable": r"H3 is not testable here",
    "no_at_or_below_chance": r"at or below random chance",
    "matched_704": r"same 704 DERMAHAIR image IDs",
    "detector_402": r"train 402/7011",
    "external_appendix": r"APPENDIX G\. EXPLORATORY EXTERNAL REAL-HAIR",
    "no_pasteback_gate": r"failed its pre-specified validation gates",
    "abbas_methodological": r"comparative methodological study",
    "no_clinical_eval_abbas": r"A clinical evaluation of DullRazor",
    "derma_values": r"35\.24 dB on DERMAHAIR against 25\.34 dB",
    "authors_condition": r"16 px condition reached 23\.50 dB",
    "heldout_dmahr": r"26\.05 dB",
    "heldout_dullrazor": r"25\.82 dB",
    "no_pre_registered": r"pre-registered",
    "no_source_paths": r"Source:|Sources:",
    "contextual_only": r"released-checkpoint comparison is contextual only",
    "figure6_cited": r"Figure 6 shows before/after examples",
    "figure7_cited": r"dataset annotations beside",
    "synthetic_overlap": r"16 were also among the 109-image hair-present",
    "geometry_matched": r"geometry-matched to the v2 arm scores",
    "gradcam_uninterpretable": r"treated as uninterpretable for lesion localisation",
    "holm_floor": r"<0\.0004",
    "reference21": r"Archive \[21\]",
    "pilot_label": r"pilot on 12 validation images|12-image pilot",
    "table_xvi_pointer": r"Table XVI reports the",
    "us_qualified": r"reference \[3\] reports United States figures",
    "sensitivity_fell": r"sensitivity fell to",
    "old_sensitivity": r"old detector specificity 0\.038, sensitivity 1\.000",
    "adamw": r"AdamW",
    "no_internal_ids": r"Astar|Cv2|Creleased|Stage E|decision D",
}
all_text = re.sub(r"\s+", " ", "\n".join(p.get_text() for p in doc))
report["checks"] = {
    k: (not bool(re.search(v, all_text, re.I))) if k.startswith("no_")
    else bool(re.search(v, all_text, re.I))
    for k, v in checks.items()
}

for i, page in enumerate(doc, 1):
    text = page.get_text()
    report["page_text"].append({"page": i, "chars": len(text),
                                "tables": re.findall(r"TABLE ([IVX]+|\d+)", text),
                                "figures": re.findall(r"Fig\. (\d+)", text),
                                "headings": [ln for ln in text.splitlines()
                                             if re.match(r"^(APPENDIX|[IVX]+\. )", ln.strip())][:5]})
    pix = page.get_pixmap(matrix=fitz.Matrix(1.25, 1.25), alpha=False)
    pix.save(str(OUT / f"page_{i:02d}.png"))

# Caption/table boundary heuristic: a page ending in a TABLE label is suspicious.
for rec in report["page_text"]:
    if rec["tables"] and rec["chars"] < 400:
        report["issues"].append(f"page {rec['page']}: mostly table with little text")
(ROOT / "artifacts/logs/paper_qc_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({"pages": doc.page_count, "checks": report["checks"],
                  "layout": report["page_text"]}, indent=2)[:5000])
