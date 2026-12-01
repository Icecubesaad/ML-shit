from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
out = []
skip = False
for ln in L:
    if 'f"[{r[\'ci_low\']:+.3f}, {r[\'ci_high\']:+.3f}]", fnum(r["p_holm"], 3)])' in ln and ln.count("lines.append") == 0:
        continue
    out.append(ln)
p.write_text("\n".join(out), encoding="utf-8")
print("removed orphan")
