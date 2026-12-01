"""E1 authors' 16 px condition and E2 fair DERMAHAIR comparison. No training."""

import modal

app = modal.App("dm-ahr-real-hair-validation")
v = modal.Volume.from_name("dmahr-vit-vol")
nv = modal.Volume.from_name("dm-ahr-real-hair-validation")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy==1.26.4", "pandas==2.2.3",
                 "pillow==11.0.0", "opencv-python-headless==4.10.0.84", "scikit-image==0.24.0",
                 "lpips==0.1.4", "tqdm==4.67.1")
    .env({"PYTHONPATH": "/root/proj/src", "PYTHONUNBUFFERED": "1",
          "DATA_ROOT": "/vol/data", "ARTIFACT_ROOT": "/vol/artifacts"})
    .add_local_dir("src", "/root/proj/src")
    .add_local_dir("configs", "/root/proj/configs")
    .add_local_dir("third_party", "/root/proj/third_party")
    .add_local_file("artifacts/logs/dermahair_repro_pairs.csv", "/root/proj/dermahair_repro_pairs.csv")
)
OUT = "/new/reports/final_round"


@app.function(image=image, gpu="A100-80GB", timeout=86400, volumes={"/vol": v, "/new": nv})
def run() -> dict:
    import hashlib
    import json
    import time
    from pathlib import Path

    import cv2
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image

    from dm_ahr_vit.config import load_config
    from dm_ahr_vit.diffusion import dmahr_adapter as ad
    from dm_ahr_vit.hair.dullrazor import apply_dullrazor

    v.reload(); nv.reload()
    out = Path(OUT); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    ad._ensure_path()
    import core.metrics as Metrics
    import lpips

    cfg = load_config("configs/dmahr.json")
    released = ad.load_model(cfg, Path("/vol/data/raw/dmahr_weights/I725000_E1083_gen.pth"), device=dev)
    cv2net = ad.load_model(cfg, Path("/vol/artifacts/exports/diffusion/cv2_sampler_dmahr_v2_final_gen.pth"), device=dev)
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()

    rep = pd.read_csv("/root/proj/dermahair_repro_pairs.csv")
    floor = rep[rep["setting"] == "hairy_input_floor"]
    valid = floor[np.isfinite(floor["psnr_up"])]["name"].tolist()
    assert len(valid) == 704, len(valid)
    root = Path("/vol/data/raw/dermahair")
    CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
    pairs = []
    for c in CLASSES:
        for p in sorted((root / "Data_Skin_with_Hair" / c).glob("*.jpg")):
            if p.name in set(valid):
                q = root / "Data_Skin_without_Hair" / c / p.name
                pairs.append({"cls": c, "name": p.name, "hairy": p, "clean": q})
    assert len(pairs) == 704, len(pairs)
    hairy = [Image.open(p["hairy"]).convert("RGB") for p in pairs]
    clean128 = [np.asarray(Image.open(p["clean"]).convert("RGB").resize((128, 128), Image.Resampling.BICUBIC))
                for p in pairs]
    names = [p["name"] for p in pairs]

    def authors16_pils(images):
        out = []
        for im in images:
            x = im.convert("RGB").resize((128, 128), Image.Resampling.BICUBIC)
            x = x.resize((16, 16), Image.Resampling.BICUBIC).resize((128, 128), Image.Resampling.BICUBIC)
            out.append(x)
        return out

    def metrics(outs, references):
        rows = []
        for o, g in zip(outs, references):
            t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)
            rows.append({"psnr_up": Metrics.calculate_psnr(o, g),
                         "ssim_up": Metrics.calculate_ssim(o, g),
                         "lpips": float(lp(t(o), t(g)).mean())})
        return pd.DataFrame(rows)

    def post(t):
        a = t.detach().float().cpu().numpy()
        a = np.clip((a + 1.0) * 127.5, 0, 255).round().astype(np.uint8)
        return [a[i].transpose(1, 2, 0) for i in range(len(a))]

    timings = {}
    # ---- E1: authors' condition, 2000 / 50 / 10 steps; 128 px at 50 / 10 ----
    e1 = []
    t0 = time.time()
    a16 = authors16_pils(hairy)
    for start in range(0, len(names), 4):
        ims, _ = ad.clean_batch(released, a16[start:start + 4], cfg, device=dev,
                                seed=42, use_bf16=False)
        m = metrics([np.asarray(x) for x in ims], clean128[start:start + 4])
        for i, row in m.iterrows():
            e1.append({"name": names[start + i], "setting": "released_authors16_2000", **row})
    timings["authors16_2000"] = time.time() - t0
    for steps in (50, 10):
        for mode in ("authors16", "ours128"):
            t0 = time.time(); rows = []
            src = a16 if mode == "authors16" else hairy
            for start in range(0, len(names), 32):
                ims, _ = ad.clean_batch(released, src[start:start + 32], cfg, device=dev,
                                        respaced=True, num_timesteps=steps, start_t=600,
                                        use_bf16=False, seed=42)
                m = metrics([np.asarray(x) for x in ims], clean128[start:start + 32])
                for i, row in m.iterrows():
                    rows.append({"name": names[start + i],
                                 "setting": f"released_{mode}_{steps}", **row})
            e1.extend(rows)
            timings[f"{mode}_{steps}"] = time.time() - t0
    e1df = pd.DataFrame(e1)
    e1df.to_csv(out / "e1_authors_condition_pairs.csv", index=False)
    e1sum = e1df.groupby("setting")[["psnr_up", "ssim_up", "lpips"]].mean().round(4)
    e1sum.to_csv(out / "e1_authors_condition_summary.csv")
    # compare with existing 128 px 2000-step result from the reproduction artifact
    repro = rep[rep["setting"] == "full_2000_bf16"].set_index("name")
    existing128 = {"psnr_up": float(repro["psnr_up"].mean()),
                   "ssim_up": float(repro["ssim_up"].mean()),
                   "lpips": float(repro["lpips"].mean())}
    a2000 = e1sum.loc["released_authors16_2000"].to_dict()
    e1_decision = {
        "within_2db_of_41_04": abs(a2000["psnr_up"] - 41.04) <= 2.0,
        "below_existing_128px_35_24": a2000["psnr_up"] < existing128["psnr_up"],
        "authors16_2000": a2000, "existing_128px_2000": existing128,
        "per_setting": e1sum.to_dict("index"),
    }
    if e1_decision["within_2db_of_41_04"]:
        e1_decision["wording"] = "reproduced under the authors' condition"
    elif e1_decision["below_existing_128px_35_24"]:
        e1_decision["wording"] = "published protocol cannot be the 16 px pipeline"
    else:
        e1_decision["wording"] = "gap reported without a reproduction claim"

    # ---- E2: hash split, tune on half, evaluate on held-out half ----
    par = lambda n: int(hashlib.sha256(n.encode()).hexdigest()[:8], 16) % 2
    tune_idx = [i for i, n in enumerate(names) if par(n) == 0]
    held_idx = [i for i, n in enumerate(names) if par(n) == 1]
    split_rows = []
    for i in range(len(names)):
        split_rows.append({"name": names[i], "cls": pairs[i]["cls"],
                           "half": "tuning" if par(names[i]) == 0 else "held_out"})
    pd.DataFrame(split_rows).to_csv(out / "e2_split.csv", index=False)
    clean_arr = [np.asarray(Image.open(p["clean"]).convert("RGB").resize((128, 128), Image.Resampling.BICUBIC))
                 for p in pairs]

    def cv2_sample(indices, t0):
        outs = []
        for start in range(0, len(indices), 32):
            ims, _ = ad.clean_batch(cv2net, [hairy[i] for i in indices[start:start + 32]], cfg,
                                    device=dev, respaced=True, num_timesteps=50,
                                    start_t=t0, use_bf16=False, seed=42)
            outs.extend([np.asarray(x) for x in ims])
        return metrics(outs, [clean_arr[i] for i in indices])

    tune_results = []
    for t in (600, 1000, 1500, 1999):
        m = cv2_sample(tune_idx, t)
        tune_results.append({"t0": t, "psnr": float(m["psnr_up"].mean()),
                             "ssim": float(m["ssim_up"].mean()), "lpips": float(m["lpips"].mean())})
    chosen_t0 = max(tune_results, key=lambda q: q["psnr"])["t0"]

    def kernel(length, angle):
        k = np.zeros((length, length), np.uint8); c = length // 2
        r = np.deg2rad(angle); dx, dy = int(round(c * np.cos(r))), int(round(c * np.sin(r)))
        cv2.line(k, (c - dx, c - dy), (c + dx, c + dy), 1, 1)
        return k

    def dull(arr, length, bh, th):
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        dark = np.zeros_like(gray); light = np.zeros_like(gray)
        for i in range(12):
            k = kernel(length, 180.0 * i / 12)
            dark = np.maximum(dark, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k))
            light = np.maximum(light, cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k))
        mask = (dark > bh).astype(np.uint8) | (light > th).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros_like(mask)
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) >= 40:
                keep[lab == i] = 1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        keep = cv2.dilate(keep, k, iterations=2)
        dc = load_config("configs/dullrazor.json")
        return apply_dullrazor(arr, keep, dc)

    dcgrid = []
    for length in (11, 17, 23):
        for bh in (18, 24):
            for th in (18, 24):
                vals = []
                for i in tune_idx:
                    arr = np.asarray(hairy[i].resize((128, 128), Image.Resampling.BICUBIC))
                    o = dull(arr, length, bh, th)
                    vals.append(Metrics.calculate_psnr(o, clean_arr[i]))
                dcgrid.append({"kernel_length": length, "blackhat": bh, "tophat": th,
                               "psnr": float(np.mean(vals))})
    chosen_dull = max(dcgrid, key=lambda q: q["psnr"])
    pd.DataFrame(tune_results).to_csv(out / "e2_cv2_t0_grid.csv", index=False)
    pd.DataFrame(dcgrid).to_csv(out / "e2_dullrazor_grid.csv", index=False)

    held_names = [names[i] for i in held_idx]
    held_rows = []
    mh = cv2_sample(held_idx, chosen_t0)
    for n, row in zip(held_names, mh.to_dict("records")):
        held_rows.append({"name": n, "method": "dmahr_rebuilt_tuned", **row})
    for i in held_idx:
        arr = np.asarray(hairy[i].resize((128, 128), Image.Resampling.BICUBIC))
        o = dull(arr, chosen_dull["kernel_length"], chosen_dull["blackhat"], chosen_dull["tophat"])
        held_rows.append({"name": names[i], "method": "dullrazor_tuned",
                          "psnr_up": Metrics.calculate_psnr(o, clean_arr[i]),
                          "ssim_up": Metrics.calculate_ssim(o, clean_arr[i]),
                          "lpips": np.nan})
    repro128 = rep[rep["setting"] == "full_2000_bf16"].set_index("name")
    for n in held_names:
        if n in repro128.index:
            r = repro128.loc[n]
            held_rows.append({"name": n, "method": "dmahr_released",
                              "psnr_up": float(r["psnr_up"]), "ssim_up": float(r["ssim_up"]),
                              "lpips": float(r["lpips"])})
    held = pd.DataFrame(held_rows)
    held.to_csv(out / "e2_heldout_pairs.csv", index=False)

    rng = np.random.default_rng(20261201)
    un = sorted(set(held["name"]))
    idxmap = {n: i for i, n in enumerate(un)}
    summary = {}
    for method, g in held.groupby("method"):
        x = g.set_index("name").loc[un, "psnr_up"].to_numpy()
        ii = rng.integers(0, len(x), size=(10000, len(x)))
        d = x[ii].mean(axis=1)
        summary[method] = {"n": len(x), "psnr": float(x.mean()),
                           "ci_low": float(np.percentile(d, 2.5)),
                           "ci_high": float(np.percentile(d, 97.5)),
                           "ssim": float(g["ssim_up"].mean())}
    result = {"e1": e1_decision, "e2": {
        "split_rule": "sha256(name)[:8] mod 2: 0=tuning, 1=held_out",
        "n_tuning": len(tune_idx), "n_held_out": len(held_idx),
        "t0_grid": (600, 1000, 1500, 1999), "chosen_t0": chosen_t0,
        "dullrazor_grid": (list(dc["kernel_length"] for dc in dcgrid), (18, 24), (18, 24)),
        "chosen_dullrazor": chosen_dull,
        "operating_resolution": "all methods resized to 128x128 for metrics; DullRazor masks computed at 128x128",
        "held_out_summary": summary, "timings": timings}}
    (out / "e1_e2_summary.json").write_text(json.dumps(result, indent=2, default=float))
    nv.commit()
    print(json.dumps(result, indent=2, default=float), flush=True)
    return result


@app.local_entrypoint()
def main():
    print(run.remote(), flush=True)
