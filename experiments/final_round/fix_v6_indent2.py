from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
start = next(i for i, l in enumerate(L) if l.strip().startswith("for a, b in ("))
end = next(i for i in range(start + 1, len(L)) if L[i].strip().startswith("return text"))
for i in range(start + 1, end):
    L[i] = "    " + L[i]
p.write_text("\n".join(L), encoding="utf-8")
print("fixed", start, end)
