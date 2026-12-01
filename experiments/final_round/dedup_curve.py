from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
out = []
prev = None
for l in L:
    if l == prev and "the curve." in l:
        continue
    out.append(l)
    prev = l
p.write_text("\n".join(out), encoding="utf-8")
print("dedup")
