from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
start = next(i for i, l in enumerate(L) if 'heading(doc, "DATA AND CODE AVAILABILITY")' in l)
end = next(i for i in range(start, len(L)) if "OUT.parent.mkdir(parents=True" in L[i])
for i in range(start + 1, end):
    if L[i].startswith("        "):
        L[i] = L[i][4:]
p.write_text("\n".join(L), encoding="utf-8")
print("fixed declarations")
