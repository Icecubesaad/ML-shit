from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
out = []
for ln in L:
    if "Macro-F1 by arm, full test and hair-present subset, three seeds. Source:" in ln:
        continue
    out.append(ln)
# remove the unindented duplicate heading immediately before the indented one
for i, ln in enumerate(out[:-1]):
    if ln == 'heading(doc, "D. Explainability", 2)' and out[i + 1].strip() == 'heading(doc, "D. Explainability", 2)':
        del out[i]
        break
p.write_text("\n".join(out), encoding="utf-8")
print("fixed")
