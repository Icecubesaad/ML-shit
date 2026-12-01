from pathlib import Path
p = Path("experiments/final_round/modal_dermahair_final.py")
s = p.read_text(encoding="utf-8")

# Replace custom condition/post helpers with a PIL-list helper
start = s.index("    def cond(images, mode):")
end = s.index("    def metrics(outs, references):")
s = s[:start] + '''    def authors16_pils(images):
        out = []
        for im in images:
            x = im.convert("RGB").resize((128, 128), Image.Resampling.BICUBIC)
            x = x.resize((16, 16), Image.Resampling.BICUBIC).resize((128, 128), Image.Resampling.BICUBIC)
            out.append(x)
        return out

''' + s[end:]

# metrics now receives numpy arrays from PIL
s = s.replace("            t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)\n"
              "            rows.append({\"psnr_up\": Metrics.calculate_psnr(o, g),\n"
              "                         \"ssim_up\": Metrics.calculate_ssim(o, g),\n"
              "                         \"lpips\": float(lp(t(o), t(g)).mean())})",
              "            t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)\n"
              "            rows.append({\"psnr_up\": Metrics.calculate_psnr(o, g),\n"
              "                         \"ssim_up\": Metrics.calculate_ssim(o, g),\n"
              "                         \"lpips\": float(lp(t(o), t(g)).mean())})")

# E1 2000-step block
old = '''    cond16 = cond(hairy, "authors16")
    for start in range(0, len(names), 4):
        c = cond16[start:start + 4]
        with torch.no_grad():
            o = released.super_resolution(c, continous=False)
        m = metrics(post(o), clean128[start:start + 4])
'''
new = '''    a16 = authors16_pils(hairy)
    for start in range(0, len(names), 4):
        ims, _ = ad.clean_batch(released, a16[start:start + 4], cfg, device=dev,
                                seed=42, use_bf16=False)
        m = metrics([np.asarray(x) for x in ims], clean128[start:start + 4])
'''
assert old in s
s = s.replace(old, new)

# E1 50/10-step block
old = '''        for mode in ("authors16", "ours128"):
            t0 = time.time(); rows = []
            c = cond(hairy, mode)
            for start in range(0, len(names), 32):
                with torch.no_grad():
                    o = ad.respaced_super_resolution(released, c[start:start + 32], steps=steps,
                                                     use_bf16=False, start_t=600, seed=42)
                m = metrics(post(o), clean128[start:start + 32])
'''
new = '''        for mode in ("authors16", "ours128"):
            t0 = time.time(); rows = []
            src = a16 if mode == "authors16" else hairy
            for start in range(0, len(names), 32):
                ims, _ = ad.clean_batch(released, src[start:start + 32], cfg, device=dev,
                                        respaced=True, num_timesteps=steps, start_t=600,
                                        use_bf16=False, seed=42)
                m = metrics([np.asarray(x) for x in ims], clean128[start:start + 32])
'''
assert old in s
s = s.replace(old, new)

# E2 cv2 sample block
old = '''    def cv2_sample(indices, t0):
        c = cond([hairy[i] for i in indices], "ours128")
        outs = []
        for start in range(0, len(indices), 32):
            with torch.no_grad():
                o = ad.respaced_super_resolution(cv2net, c[start:start + 32], steps=50,
                                                 use_bf16=False, start_t=t0, seed=42)
            outs.extend(post(o))
        return metrics(outs, [clean_arr[i] for i in indices])
'''
new = '''    def cv2_sample(indices, t0):
        outs = []
        for start in range(0, len(indices), 32):
            ims, _ = ad.clean_batch(cv2net, [hairy[i] for i in indices[start:start + 32]], cfg,
                                    device=dev, respaced=True, num_timesteps=50,
                                    start_t=t0, use_bf16=False, seed=42)
            outs.extend([np.asarray(x) for x in ims])
        return metrics(outs, [clean_arr[i] for i in indices])
'''
assert old in s
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("fixed", s.count("respaced_super_resolution"), "remaining direct calls")
