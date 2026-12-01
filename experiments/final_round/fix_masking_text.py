from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
for i, l in enumerate(L):
    if "classical arm has the largest lesion-masking" in l:
        L[i] = '            "classical arm has the largest lesion-masking confidence-drop point estimate, but its "'
        if "\\n'" in L[i + 1]:
            L[i + 1] = '            "interval overlaps that of the original arm (Table XVI). "'
        break
p.write_text("\n".join(L), encoding="utf-8")
print("fixed")
