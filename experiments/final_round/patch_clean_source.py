from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")
old = '    return text\n\nROMAN ='
assert s.count(old) == 1, s.count(old)
s = s.replace(old, '    text = text.split(" Source:")[0]\n    return text\n\n\nROMAN =')
p.write_text(s, encoding="utf-8")
print("clean source added")
