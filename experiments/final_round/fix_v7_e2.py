from pathlib import Path
p = Path("scripts/94_build_full_paper.py")
L = p.read_text(encoding="utf-8").split("\n")
start = next(i for i, l in enumerate(L) if l.strip().startswith('e2 = E12["e2"]'))
end = next(i for i in range(start, len(L)) if 'heading(doc, "B. Hair-Removal Image Quality", 2)' in L[i])
block = '''    e2 = E12["e2"]
    e2rows = []
    for key, label, protocol in (
        ("dmahr_released", "Released checkpoint", "2,000 steps, 128 px condition"),
        ("dmahr_rebuilt_tuned", "DM-AHR-rebuilt", "t0=" + str(e2["chosen_t0"]) + ", tuned on tuning half"),
        ("dullrazor_tuned", "DullRazor", "kernel " + str(e2["chosen_dullrazor"]["kernel_length"]) +
         ", thresholds " + str(e2["chosen_dullrazor"]["blackhat"]) + "/" +
         str(e2["chosen_dullrazor"]["tophat"]) + ", tuned on tuning half")):
        q = e2["held_out_summary"][key]
        e2rows.append([label, str(q["n"]), fnum(q["psnr"], 2),
                       "[{:+.2f}, {:+.2f}]".format(q["ci_low"], q["ci_high"]),
                       fnum(q["ssim"], 3), protocol])
    table(doc, ["Method", "Held-out n", "PSNR (dB)", "95% CI", "SSIM", "Protocol"], e2rows,
          caption="Exploratory DERMAHAIR hash-split evaluation. Tuning n=" +
          str(e2["n_tuning"]) + ", held-out n=" + str(e2["n_held_out"]) +
          "; all methods scored at 128 px; pair-level percentile bootstrap, 10,000 resamples.")
'''.split("\n")
L[start:end] = block
p.write_text("\n".join(L), encoding="utf-8")
print("fixed e2 block")
