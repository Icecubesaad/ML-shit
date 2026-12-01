from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
for i, l in enumerate(L):
    if 'para(doc, "As an exploratory check that mirrors' in l:
        for j in range(i, i + 7):
            L[j] = L[j][4:] if L[j].startswith("        ") else L[j]
        break
p.write_text("\n".join(L), encoding="utf-8")
print("fixed e4 indent")
