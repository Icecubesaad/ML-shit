from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")
repl = [
 ('heading(doc, "D. Explainability", 2)', 'heading(doc, "E. Explainability", 2)', 1),
 ('heading(doc, "E. Real Hair, Lesion Preservation and Iteration Decision", 2)', 'heading(doc, "F. Real Hair, Lesion Preservation and Iteration Decision", 2)', 1),
 ('heading(doc, "F. Implementation Verification", 2)', 'heading(doc, "G. Implementation Verification", 2)', 1),
 ('heading(doc, "D. Threats to Validity", 2)', 'heading(doc, "E. Threats to Validity", 2)', 1),
]
for old, new, count in repl:
    # replace only the occurrence after the Results heading by using rfind for the first two
    if old == 'heading(doc, "D. Explainability", 2)':
        i = s.rfind(old)
        assert i > 0
        s = s[:i] + new + s[i+len(old):]
    else:
        assert s.count(old) == count, (old, s.count(old))
        s = s.replace(old, new, count)
p.write_text(s, encoding="utf-8")
print("headings fixed")
