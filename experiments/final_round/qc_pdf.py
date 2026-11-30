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
    "stop_reason_table": r"STOP because pre-registered gate \(b\) failed",
    "no_725k_stop": r"STOP because a ~725k",
    "h1_mixed": r"H1 is (mixed|benchmark-dependent)",
    "h2_underpowered": r"H2 (is|remains) inconclusive and underpowered",
    "h3_inconclusive": r"H3 (is|remains) inconclusive",
    "random_patch": r"near the random-patch baseline",
    "no_at_or_below_chance": r"at or below random chance",
    "matched_704": r"same 704 DERMAHAIR image IDs",
    "detector_402": r"train 402/7011",
    "external_appendix": r"APPENDIX G\. EXPLORATORY EXTERNAL REAL-HAIR",
    "pasteback_gate": r"failed its pre-registered validation gates",
    "cost_hours": r"GPU-h",
    "abbas_methodological": r"comparative methodological study",
    "no_clinical_eval_abbas": r"A clinical evaluation of DullRazor",
}
all_text = re.sub(r"\s+", " ", "\n".join(p.get_text() for p in doc))
report["checks"] = {k: bool(re.search(v, all_text, re.I)) for k, v in checks.items()}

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
