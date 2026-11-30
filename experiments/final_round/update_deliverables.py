"""Preserve the pre-revision PDF and refresh the client ZIP with revised artifacts."""
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZIP = Path(r"C:\Users\saadq\Downloads\DM-AHR-ViT_Full_Deliverables.zip")
TMP = ZIP.with_suffix(".tmp.zip")

with zipfile.ZipFile(ZIP) as z:
    original_pdf = z.read("research_paper/Full_Research_Paper.pdf")
preserved = ROOT / "artifacts/reports/Full_Research_Paper.pre_revision.pdf"
if not preserved.exists():
    preserved.write_bytes(original_pdf)
    print("preserved", preserved.name, len(original_pdf))
else:
    print("kept existing preserved original", preserved.name, preserved.stat().st_size)

replacements = {
    "research_paper/Full_Research_Paper.pdf": ROOT / "artifacts/reports/Full_Research_Paper.pdf",
    "research_paper/Full_Research_Paper.docx": ROOT / "artifacts/reports/Full_Research_Paper.docx",
}
additions = {
    "reports/final_numerical_reconciliation.md": ROOT / "reports/final_numerical_reconciliation.md",
    "reports/paper_defects.md": ROOT / "reports/paper_defects.md",
    "reports/paper_qc_pages.md": ROOT / "reports/paper_qc_pages.md",
    "scripts/94_build_full_paper.py": ROOT / "scripts/94_build_full_paper.py",
    "artifacts/logs/final_reconciliation.json": ROOT / "artifacts/logs/final_reconciliation.json",
    "artifacts/logs/paper_qc_report.json": ROOT / "artifacts/logs/paper_qc_report.json",
    "artifacts/logs/paper_gate_report.json": ROOT / "artifacts/logs/paper_gate_report.json",
    "reports/gradcam_border_prespec.md": ROOT / "reports/gradcam_border_prespec.md",
    "reports/final_round/gradcam_cause_per_image.csv": ROOT / "reports/final_round/gradcam_cause_per_image.csv",
    "reports/final_round/gradcam_cause_summary.json": ROOT / "reports/final_round/gradcam_cause_summary.json",
    "reports/final_round/fig6_selection.csv": ROOT / "reports/final_round/fig6_selection.csv",
    "reports/final_round/fig6_summary.json": ROOT / "reports/final_round/fig6_summary.json",
    "reports/final_round/fig6_dullrazor_hairflagged_20.png": ROOT / "reports/final_round/fig6_dullrazor_hairflagged_20.png",
    "scripts/check_paper_gates.py": ROOT / "scripts/check_paper_gates.py",
    "experiments/final_round/patch_final_v5.py": ROOT / "experiments/final_round/patch_final_v5.py",
}

with zipfile.ZipFile(ZIP) as src, zipfile.ZipFile(TMP, "w", zipfile.ZIP_DEFLATED) as dst:
    present = set(src.namelist())
    seen = set()
    for info in src.infolist():
        if info.filename in seen:
            continue
        seen.add(info.filename)
        if info.filename in replacements:
            data = replacements[info.filename].read_bytes()
        elif info.filename in additions:
            data = additions[info.filename].read_bytes()
        else:
            data = src.read(info.filename)
        dst.writestr(info.filename, data)
    for name, path in additions.items():
        if name not in present:
            dst.writestr(name, path.read_bytes())
TMP.replace(ZIP)
print("updated", ZIP.name, ZIP.stat().st_size)
