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
    "artifacts/reports/Supplement.docx": ROOT / "artifacts/reports/Supplement.docx",
    "artifacts/reports/Supplement.pdf": ROOT / "artifacts/reports/Supplement.pdf",
    "reports/prereg_final.md": ROOT / "reports/prereg_final.md",
    "reports/compute_plan.md": ROOT / "reports/compute_plan.md",
    "reports/spend_log.md": ROOT / "reports/spend_log.md",
    "reports/changelog_final.md": ROOT / "reports/changelog_final.md",
    "reports/declarations.md": ROOT / "reports/declarations.md",
    "reports/cover_letter.md": ROOT / "reports/cover_letter.md",
    "reports/claim_checklist.md": ROOT / "reports/claim_checklist.md",
    "reports/final_round/e1_e2_summary.json": ROOT / "reports/final_round/e1_e2_summary.json",
    "reports/final_round/e1_authors_condition_pairs.csv": ROOT / "reports/final_round/e1_authors_condition_pairs.csv",
    "reports/final_round/e2_heldout_pairs.csv": ROOT / "reports/final_round/e2_heldout_pairs.csv",
    "reports/final_round/e3_gate_certification.json": ROOT / "reports/final_round/e3_gate_certification.json",
    "reports/final_round/e4_summary.json": ROOT / "reports/final_round/e4_summary.json",
    "reports/final_round/e4_predictions.csv": ROOT / "reports/final_round/e4_predictions.csv",
    "reports/final_round/e4_bootstrap.csv": ROOT / "reports/final_round/e4_bootstrap.csv",
    "reports/final_round/e4_paired_differences.csv": ROOT / "reports/final_round/e4_paired_differences.csv",
    "reports/final_round/e5_summary.json": ROOT / "reports/final_round/e5_summary.json",
    "reports/final_round/e5_threshold_sweep.png": ROOT / "reports/final_round/e5_threshold_sweep.png",
    "reports/final_round/fig7_detector_vs_annotation.png": ROOT / "reports/final_round/fig7_detector_vs_annotation.png",
    "reports/final_round/xai_overlay_final.png": ROOT / "reports/final_round/xai_overlay_final.png",
    "reports/final_round/rollout_discard_ratio.csv": ROOT / "reports/final_round/rollout_discard_ratio.csv",
    "artifacts/figures/iteration_curve_final.png": ROOT / "artifacts/figures/iteration_curve_final.png",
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
