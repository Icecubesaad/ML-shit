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
preserved.write_bytes(original_pdf)
print("preserved", preserved.name, len(original_pdf))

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
}

with zipfile.ZipFile(ZIP) as src, zipfile.ZipFile(TMP, "w", zipfile.ZIP_DEFLATED) as dst:
    for info in src.infolist():
        if info.filename in replacements:
            data = replacements[info.filename].read_bytes()
        else:
            data = src.read(info.filename)
        dst.writestr(info.filename, data)
    for name, path in additions.items():
        dst.writestr(name, path.read_bytes())
TMP.replace(ZIP)
print("updated", ZIP.name, ZIP.stat().st_size)
