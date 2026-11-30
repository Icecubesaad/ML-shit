"""Stale-phrase and cross-reference gates for the generated research paper.

Reads the rendered PDF only; writes artifacts/logs/paper_gate_report.json.
Run after every rebuild: py scripts/check_paper_gates.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "artifacts/reports/Full_Research_Paper.pdf"
OUT = ROOT / "artifacts/logs/paper_gate_report.json"

# phrase -> context that makes an occurrence an explicit correction rather than a stale claim
STALE_PHRASES = {
    "STOP because a ~725k checkpoint was 2.88 dB worse": "",
    "at or below random chance": "",
    "A clinical evaluation of DullRazor": "",
    "pre-registered": "",
    "25.36 dB for our Cv2 arm": "",
    "404/7011": "superseded",
    "The released iteration-curve evidence.": "",
    "random-patch baseline from the earlier eight-seed analysis": "",
    "H3 is inconclusive": "",
    "H3 remains inconclusive": "",
    "A pre-specified per-image diagnosis on": "",
}


def roman(n: int) -> str:
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
            (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
            (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for value, sym in vals:
        while n >= value:
            out += sym
            n -= value
    return out


def main() -> int:
    doc = fitz.open(PDF)
    raw = "\n".join(p.get_text() for p in doc)
    text = re.sub(r"\s+", " ", raw)
    results = []

    found = []
    for phrase, allowed in STALE_PHRASES.items():
        for m in re.finditer(re.escape(phrase), text, re.I):
            context = text[max(0, m.start() - 200):m.end() + 200]
            if not allowed or allowed.lower() not in context.lower():
                found.append(phrase)
                break
    results.append({
        "gate": "G-PHRASE",
        "status": "FAIL" if found else "PASS",
        "detail": "stale phrases present: " + "; ".join(dict.fromkeys(found)) if found
                  else f"{len(STALE_PHRASES)} stale phrases checked; none active",
    })

    fig_labels = [int(n) for n in re.findall(r"^Fig\. (\d+)\.", raw, re.M)]
    prose_figs = [int(n) for n in re.findall(r"Figure (\d+)", raw)]
    fig_ok = fig_labels == list(range(1, len(fig_labels) + 1))
    refs_ok = all(1 <= n <= len(fig_labels) for n in prose_figs)
    table_labels = re.findall(r"^TABLE ([IVXLCDM]+|\d+)", raw, re.M)
    expected = [roman(i) for i in range(1, len(table_labels) + 1)]
    tbl_ok = table_labels == expected
    dup_ok = len(fig_labels) == len(set(fig_labels)) and len(table_labels) == len(set(table_labels))
    n_def = len(re.findall(r"pre-specified \(committed before the run\)", text))
    results.append({
        "gate": "G-TERM",
        "status": "PASS" if n_def == 1 else "FAIL",
        "detail": f"long-form definition occurrences={n_def}; expected exactly 1 in III.G",
    })

    results.append({
        "gate": "G-XREF",
        "status": "PASS" if (fig_ok and refs_ok and tbl_ok and dup_ok) else "FAIL",
        "detail": (f"figures={len(fig_labels)} sequential={fig_ok} prose_refs_ok={refs_ok}; "
                   f"tables={len(table_labels)} sequential={tbl_ok} unique={dup_ok}"),
    })

    report = {"pdf": str(PDF.relative_to(ROOT)), "pages": doc.page_count,
              "gates": results,
              "status": "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    for r in results:
        print(f"{r['gate']:<10} {r['status']:<4} {r['detail']}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
