from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
for i, l in enumerate(L):
    if l.strip().startswith('"The three excluded pairs have pixel-identical'):
        if "para(doc," not in l:
            L[i] = "    para(doc, " + l.lstrip()
        break
p.write_text("\n".join(L), encoding="utf-8")
print("fixed")
