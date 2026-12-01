"""Stale-phrase, cross-reference, abstract-length and verdict gates for the revised paper."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "artifacts/reports/Full_Research_Paper.pdf"
OUT = ROOT / "artifacts/logs/paper_gate_report.json"

STALE = [
    "predicted to degrade", "measurably worse", "paying to reproduce",
    "only the input image directory", "Astar", "R_v2", "Stage E", "decision D",
    "Pre-registered", "pre-registered", "Cv2", "Creleased", "Source:",
]

VERDICTS = {
    "H1": r"H1 is mixed and benchmark-dependent",
    "H2": r"H2 is inconclusive and underpowered",
    "H3": r"H3 is not testable here",
}


def roman(n):
    vals = [(1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),(90,"XC"),
            (50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s; n -= v
    return out


def main():
    doc = fitz.open(PDF)
    raw = "\n".join(p.get_text() for p in doc)
    text = re.sub(r"\s+", " ", raw)
    results = []

    found = [p for p in STALE if p.lower() in text.lower()]
    found += ["raised ... sensitivity"] if re.search(r"raised.{0,40}sensitivity", text, re.I) else []
    results.append({"gate": "G-PHRASE", "status": "FAIL" if found else "PASS",
                    "detail": "stale phrases: " + "; ".join(found) if found else f"{len(STALE)} phrases checked"})

    figs = [int(n) for n in re.findall(r"^Fig\. (\d+)\.", raw, re.M)]
    prose = [int(n) for n in re.findall(r"Figure (\d+)", raw)]
    tbls = re.findall(r"^TABLE ([IVXLCDM]+|\d+)", raw, re.M)
    ok = (figs == list(range(1, len(figs)+1)) and
          all(1 <= n <= len(figs) for n in prose) and
          tbls == [roman(i) for i in range(1, len(tbls)+1)] and
          len(tbls) == len(set(tbls)))
    results.append({"gate": "G-XREF", "status": "PASS" if ok else "FAIL",
                    "detail": f"figures={len(figs)} tables={len(tbls)} prose_refs_ok={all(1 <= n <= len(figs) for n in prose)}"})

    m = re.search(r"Abstract\s+(.*?)\s+Index Terms", text, re.I)
    words = len(m.group(1).split()) if m else 0
    results.append({"gate": "G-ABSTRACT", "status": "PASS" if 0 < words <= 250 else "FAIL",
                    "detail": f"abstract word count={words} (limit 250)"})

    disc = text[text.find("VI. DISCUSSION"):text.find("REFERENCES")]
    missing = [k for k, pat in VERDICTS.items()
               if not re.search(pat, text, re.I) or not re.search(pat, disc, re.I)]
    results.append({"gate": "G-VERDICT", "status": "FAIL" if missing else "PASS",
                    "detail": "missing or inconsistent verdicts: " + ",".join(missing) if missing
                              else "abstract and discussion agree"})

    report = {"pdf": str(PDF.relative_to(ROOT)), "pages": doc.page_count, "gates": results,
              "status": "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"}
    OUT.write_text(json.dumps(report, indent=2))
    for r in results:
        print(f"{r['gate']:<12} {r['status']:<4} {r['detail']}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
