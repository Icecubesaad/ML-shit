from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")

# clean_text body: indent lines 75-83 by 4 spaces
for i, l in enumerate(L):
    if l == "def clean_text(text):":
        j = i + 1
        while j < len(L) and L[j] != "":
            L[j] = "    " + L[j]
            j += 1
        break

# para(): r/set_font/return should be at 4 spaces, not inside `if first:`
for i, l in enumerate(L):
    if l.strip() == "r = p.add_run(clean_text(text))":
        for k in (i, i + 1, i + 2):
            L[k] = L[k].lstrip()
            L[k] = "    " + L[k]
        break
p.write_text("\n".join(L), encoding="utf-8")
print("fixed")
