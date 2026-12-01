from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
for i, l in enumerate(L):
    if l.strip() == "doc.add_page_break()" and l.startswith("        "):
        L[i] = "    doc.add_page_break()"
    if 'E12["e1"]["wording"]' in l:
        L[i] = '    "41.04 dB not reproduced at 128 px or under the tested 16 px condition"],'
p.write_text("\n".join(L), encoding="utf-8")
print("fixed misc")
