from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")
old = "so overlap values are area-dependent. Table XVII reports the"
assert s.count(old) == 1, s.count(old)
p.write_text(s.replace(old, "so overlap values are area-dependent. Table XVI reports the"), encoding="utf-8")
print("fixed pointer")
