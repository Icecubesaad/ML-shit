"""Final submission-ready edits to scripts/94_build_full_paper.py.

All experimental numbers come from artifacts via REC / FINAL / E1 / E2 / E4.
Line-block matching uses unique markers and preserves relative indentation.
"""
import re
from pathlib import Path

p = Path("scripts/94_build_full_paper.py")
s = p.read_text(encoding="utf-8")
LINES = s.split("\n")


def rep_mark(first, new, last=None):
    global s, LINES
    hits = [i for i, ln in enumerate(LINES) if first in ln]
    assert len(hits) == 1, (len(hits), first[:110])
    i0 = hits[0]
    i1 = i0 if last is None else next((i for i in range(i0, len(LINES)) if last in LINES[i]), None)
    assert i1 is not None, last
    base = LINES[i0][:len(LINES[i0]) - len(LINES[i0].lstrip())]
    out = []
    for ln in new.strip("\n").split("\n"):
        k = len(ln) - len(ln.lstrip("@"))
        out.append(base + "    " * (k - 1) + ln[k:].lstrip() if k else ln)
    if last is not None and last != first:
        assert last in "\n".join(out), ("last marker missing from replacement", last)
    LINES[i0:i1 + 1] = out
    s = "\n".join(LINES)


# ---- additional artifact loads ----
rep_mark('SMP_CFG = _json.loads((ROOT / "configs/sampling.json").read_text())',
         '@SMP_CFG = _json.loads((ROOT / "configs/sampling.json").read_text())\n'
         '@FINAL = _json.loads((LOGS / "final_stats.json").read_text())\n'
         '@LM = pd.read_csv(FR / "lesion_masking_paired.csv")\n'
         '@OC = pd.read_csv(FR / "offcentre_table.csv")\n'
         '@PC8 = pd.read_csv(FR / "per_class_8seed.csv")\n'
         '@E5 = _json.loads((FR / "e5_summary.json").read_text())\n'
         '@E3 = _json.loads((FR / "e3_gate_certification.json").read_text())\n'
         '@E12 = _json.loads((FR / "e1_e2_summary.json").read_text())\n'
         '@E4R = _json.loads((FR / "e4_summary.json").read_text())')

# ---- display-name sanitising for all emitted text ----
rep_mark('ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",',
         '@ARM_DISPLAY = {"A": "Orig", "B": "DullRazor", "Astar": "Orig-128",\n'
         '@               "Cv2": "DM-AHR-rebuilt", "Creleased": "DM-AHR-released",\n'
         '@               "C": "DM-AHR-defective", "hairy": "original hair-added"}\n'
         '@\n'
         '@def clean_text(text):\n'
         '@    text = str(text)\n'
         '@    for a, b in (("Cv2", "DM-AHR-rebuilt"), ("Creleased", "DM-AHR-released"),\n'
         '@                 ("Astar", "Orig-128"), ("A*", "Orig-128"),\n'
         '@                 ("decision D36", "an earlier validation gate"),\n'
         '@                 ("Stage E", "a later validation stage"),\n'
         '@                 ("Phase 3", "the detector-retuning stage"),\n'
         '@                 ("R_v2", "the current protocol")):\n'
         '@        text = text.replace(a, b)\n'
         '@    return text\n'
         '@\n'
         '@ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",',
         'ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",')

# apply clean_text in para / table / figure
rep_mark('        pf.first_line_indent = Inches(0.18)',
         '@        pf.first_line_indent = Inches(0.18)\n'
         '@    r = p.add_run(clean_text(text))\n'
         '@    set_font(r, size, bold, italic)\n'
         '@    return p',
         '    return p')
rep_mark('        set_font(p.add_run(f"TABLE {label}\\n{caption}"), 8, True)',
         '@        set_font(p.add_run(clean_text(f"TABLE {label}\\n{caption}").split(" Source:")[0]), 8, True)',
         '        set_font(p.add_run(f"TABLE {label}\\n{caption}"), 8, True)')
rep_mark('        set_font(p.add_run(str(h)), 8, True)',
         '@        set_font(p.add_run(clean_text(h)), 8, True)',
         '        set_font(p.add_run(str(h)), 8, True)')
rep_mark('            set_font(p.add_run(str(val)), 8)',
         '@            set_font(p.add_run(clean_text(ARM_DISPLAY.get(val, val))), 8)',
         '            set_font(p.add_run(str(val)), 8)')
rep_mark('    set_font(c.add_run(f"Fig. {FIG}. {caption}"), 8)',
         '@    set_font(c.add_run(clean_text(f"Fig. {FIG}. {caption}").split(" Source:")[0]), 8)',
         '    set_font(c.add_run(f"Fig. {FIG}. {caption}"), 8)')

# ---- optimizer and stopping schedule ----
rep_mark('" px input, Adam with learning rate " +',
         '@     " px input, AdamW with learning rate " +')
rep_mark('heading(doc, "C. Hair Screening and Retuning", 2)',
         '@para(doc, "The cosine schedule spanned 100 epochs with five warm-up epochs; early "\n'
         '@         "stopping occurred at a median of " + str(FINAL["training_schedule"]["median_epoch"]) +\n'
         '@         " epochs in the archived training results, where the learning rate was still " +\n'
         '@         fnum(FINAL["training_schedule"]["lr_fraction_at_median_stop"], 2) +\n'
         '@         " of peak. The class-weight and augmentation settings therefore apply to a "\n'
         '@         "short, high-learning-rate training phase.")\n'
         '@heading(doc, "C. Hair Screening and Retuning", 2)',
         'heading(doc, "C. Hair Screening and Retuning", 2)')

p.write_text("\n".join(LINES), encoding="utf-8")
print("part 1 patched", len(s))
