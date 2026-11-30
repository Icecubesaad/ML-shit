from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
for i, l in enumerate(L):
    if "final_round/gradcam_cause_per_image.csv." in l:
        L[i] = '                   "final_round/gradcam_cause_per_image.csv.")'
        break
p.write_text("\n".join(L), encoding="utf-8")
print("fixed", i + 1, repr(L[i]))
