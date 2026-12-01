from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")

new1 = '''    para(doc, "On real hair, the released model changed a mean " +
              fnum(EXT["dm_ahr_base"]["hair_changed_mean"], 3) + " of the detector-flagged "
              "hair-region fraction and retuned DullRazor changed " +
              fnum(EXT["dullrazor"]["hair_changed_mean"], 3) + "; paired natural hairless "
              "references do not exist, so these are proxy measures only (Table XVII). "
              "The iteration decision re-scored the available fp32 snapshots: " +
              fnum(E3["snapshots"]["base50k"]["mean"], 3) + " dB at 50k, " +
              fnum(E3["snapshots"]["ft_v2"]["mean"], 3) + " dB at 70k and " +
              fnum(E3["snapshots"]["released"]["mean"], 3) + " dB for the released "
              "checkpoint, with paired intervals in the supplement. The released checkpoint has "
              "unknown provenance and may overlap the public pairs, so it is out-of-distribution "
              "relative to our train/val lineage; that comparison is contextual and is not used "
              "as evidence about our own iteration curve. The four GO gates were: (a) val L1 "
              "still falling, PASS with a recent-5k caveat; (b) at least 0.5 dB per doubling "
              "with CI above zero, FAIL; (c) ceiling within 0.01 of A, NOT RUN; "
              "(d) no recipe shortcut, NOT RUN. The rule therefore returned STOP. Figure 5 shows "
              "the curve.")'''.split("\n")

i = next(i for i, l in enumerate(L) if "On real hair the released model left strands largely intact" in l)
j = next(i for i, l in enumerate(L[i:], i) if "The rule therefore returned STOP" in l)
L[i:j+1] = new1

new2 = '''               "to the available snapshots (50k, 70k and the released checkpoint), all "
               "re-scored in fp32 on the same validation pairs. The 25k and 55k checkpoints "
               "are absent from the volume, so the archived point estimate could not be "
               "re-certified. Gate (b) remained FAIL: no doubling pair with a per-pair CI "
               "was available, and the certified 50k-to-70k gain was " +
               fnum(E3["comparisons"]["ft_v2_minus_base50k"]["mean"], 3) + " dB (95% CI " +
               fnum(E3["comparisons"]["ft_v2_minus_base50k"]["ci_low"], 3) + " to " +
               fnum(E3["comparisons"]["ft_v2_minus_base50k"]["ci_high"], 3) + "), below the "
               "0.5 dB bar; gates (c) and (d) were not run after the STOP. The "
               "released-checkpoint comparison is contextual only and was not used as "
               "iteration-curve evidence for our lineage. Stopping followed the "
               "pre-specified rule, not a claim that longer training was proven worse. "
               "Reporting a null result honestly is a valid outcome.")'''.split("\n")

i = next(i for i, l in enumerate(L) if "to our own lineage of three snapshots at 25k, 50k and 55k" in l)
j = next(i for i, l in enumerate(L[i:], i) if '"result honestly is a valid outcome.")' in l)
L[i:j+1] = new2
p.write_text("\n".join(L), encoding="utf-8")
print("iteration text fixed")
