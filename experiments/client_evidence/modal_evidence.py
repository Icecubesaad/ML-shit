"""Client-requested evidence only. No model changes, no improvement work.

(1) Our released-checkpoint adapter vs the authors' own upstream sampler on 10 DERMAHAIR pairs.
(2) 20 DullRazor before/after images with the frozen kernel/threshold values and lesion-mask change.
All outputs go to /new/reports/client_evidence on the dedicated volume.
"""

from __future__ import annotations

import modal

APP = "dm-ahr-real-hair-validation"
app = modal.App(APP)
v = modal.Volume.from_name("dmahr-vit-vol")
nv = modal.Volume.from_name("dm-ahr-real-hair-validation")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy==1.26.4", "pandas==2.2.3",
                 "pillow==11.0.0", "opencv-python-headless==4.10.0.84", "scikit-image==0.24.0",
                 "matplotlib==3.9.2", "tensorboardX", "tqdm==4.67.1")
    .env({"PYTHONPATH": "/root/proj/src", "PYTHONUNBUFFERED": "1",
          "DATA_ROOT": "/vol/data", "ARTIFACT_ROOT": "/vol/artifacts",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("src", "/root/proj/src")
    .add_local_dir("configs", "/root/proj/configs")
    .add_local_dir("third_party", "/root/proj/third_party")
    .add_local_dir("scripts", "/root/proj/scripts")
)

OUT = "/new/reports/client_evidence"
CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")


@app.function(image=image, cpu=2, memory=4096, timeout=1200, volumes={"/vol": v, "/new": nv})
def prepare() -> dict:
    from pathlib import Path

    import pandas as pd

    v.reload()
    nv.reload()
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)

    # (1) first 10 DERMAHAIR pairs in the same deterministic order as the 707-pair repro
    pairs = []
    root = Path("/vol/data/raw/dermahair")
    for c in CLASSES:
        for p in sorted((root / "Data_Skin_with_Hair" / c).glob("*.jpg")):
            q = root / "Data_Skin_without_Hair" / c / p.name
            if q.exists():
                pairs.append({"cls": c, "name": p.name, "hairy": str(p), "clean": str(q)})
    ten = pairs[:10]
    pd.DataFrame(ten).to_csv(out / "point1_ten_pairs.csv", index=False)

    # (2) 20 HAM10000 validation images with lesion masks (deterministic: first 20 val rows)
    splits = pd.read_csv("/vol/data/manifests/splits.csv")
    val = splits[splits["split"] == "val"].head(20).reset_index(drop=True)
    masks = pd.read_csv("/vol/data/manifests/mask_manifest_x1.csv")
    masks = masks[(masks["split"] == "val") & (masks["status"] == "ok")]
    mof = dict(zip(masks["image_id"], masks["mask_path"]))
    rows = []
    for r in val.itertuples(index=False):
        if r.image_id not in mof:
            continue
        rows.append({"image_id": r.image_id, "dx": r.dx, "group_id": r.group_id,
                     "image": f"/vol/data/raw/isic_212/images/{r.image_id}.jpg",
                     "mask": mof[r.image_id]})
    pd.DataFrame(rows).to_csv(out / "point2_twenty_ham_val.csv", index=False)
    nv.commit()
    return {"dermahair_pairs": len(ten), "ham_val_with_masks": len(rows)}


@app.function(image=image, gpu="A100-80GB", timeout=86400, volumes={"/vol": v, "/new": nv})
def upstream_compare() -> dict:
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image

    from dm_ahr_vit.config import load_config, sha256_file
    from dm_ahr_vit.diffusion import dmahr_adapter as ad

    v.reload()
    nv.reload()
    ad._ensure_path()
    import core.metrics as Metrics  # authors' original metrics module
    import model as Model           # authors' original model/sampler

    cfg = load_config("configs/dmahr.json")
    dev = "cuda"
    out = Path(OUT)
    pairs = pd.read_csv(out / "point1_ten_pairs.csv")
    ckpt = Path("/vol/data/raw/dmahr_weights/I725000_E1083_gen.pth")
    hairy = [Image.open(r.hairy).convert("RGB") for r in pairs.itertuples(index=False)]
    clean = [np.asarray(Image.open(r.clean).convert("RGB").resize((128, 128), Image.Resampling.BICUBIC))
             for r in pairs.itertuples(index=False)]

    # Authors' original code: Model.create_model + feed_data/test(continous=True) + tensor2img
    opt = ad.build_opt(cfg)
    diffusion = Model.create_model(opt)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: t for k, t in state.items()}
    diffusion.netG.load_state_dict(state, strict=True)
    diffusion.netG.to(dev).eval()
    diffusion.set_new_noise_schedule(opt["model"]["beta_schedule"]["val"], schedule_phase="val")

    # Our adapter: same released checkpoint through dmahr_adapter.clean_batch
    net = ad.load_model(cfg, ckpt, device=dev)

    rows = []
    for i, (hairy_img, gt) in enumerate(zip(hairy, clean)):
        x = ad.preprocess([hairy_img], int(cfg["native_resolution"])).to(dev)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        diffusion.feed_data({"SR": x, "HR": x})
        diffusion.test(continous=True)
        upstream = Metrics.tensor2img(diffusion.get_current_visuals()["SR"][-1])  # uint8 HWC

        ours_pil = ad.clean_batch(net, [hairy_img], cfg, device=dev, seed=42,
                                  num_timesteps=None, use_bf16=False, respaced=False)[0][0]
        ours = np.asarray(ours_pil.convert("RGB"))

        rows.append({
            "pair": pairs.iloc[i]["name"], "cls": pairs.iloc[i]["cls"],
            "upstream_vs_ours_max_abs": float(np.abs(upstream.astype(int) - ours.astype(int)).max()),
            "upstream_vs_ours_mean_abs": float(np.abs(upstream.astype(int) - ours.astype(int)).mean()),
            "upstream_psnr_vs_clean": float(Metrics.calculate_psnr(upstream, gt)),
            "ours_psnr_vs_clean": float(Metrics.calculate_psnr(ours, gt)),
            "upstream_ssim_vs_clean": float(Metrics.calculate_ssim(upstream, gt)),
            "ours_ssim_vs_clean": float(Metrics.calculate_ssim(ours, gt)),
        })
        Image.fromarray(upstream).save(out / f"p1_{i:02d}_authors_upstream.png")
        ours_pil.save(out / f"p1_{i:02d}_our_adapter.png")
        Image.fromarray(gt).save(out / f"p1_{i:02d}_clean_reference.png")
        hairy_img.save(out / f"p1_{i:02d}_hairy_input.png")

    df = pd.DataFrame(rows)
    df.to_csv(out / "point1_upstream_vs_adapter_10pairs.csv", index=False)
    summary = {
        "n_pairs": len(df), "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "native_resolution": int(cfg["native_resolution"]),
        "num_timesteps": int(cfg["num_timesteps"]),
        "sampler": "authors: Model.create_model + test(continous=True), 2000 steps; ours: clean_batch(respaced=False, fp32), seed 42",
        "normalization": "PIL RGB -> tensor in [-1,1], resize 128 BICUBIC, tensor2img/postprocess back to uint8",
        "authors_code_sha256": {p: sha256_file(f"/root/proj/third_party/dmahr/{p}")
                                for p in ("model/model.py", "model/sr3_modules/diffusion.py", "core/metrics.py")},
        "config_sha256": sha256_file("/root/proj/configs/dmahr.json"),
        "mean_max_abs_diff": float(df["upstream_vs_ours_max_abs"].mean()),
        "mean_abs_diff": float(df["upstream_vs_ours_mean_abs"].mean()),
        "mean_upstream_psnr": float(df["upstream_psnr_vs_clean"].mean()),
        "mean_ours_psnr": float(df["ours_psnr_vs_clean"].mean()),
    }
    (out / "point1_summary.json").write_text(json.dumps(summary, indent=2))
    nv.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(image=image, cpu=4, memory=16384, timeout=3600, volumes={"/vol": v, "/new": nv})
def dullrazor_sheet() -> dict:
    import json
    from pathlib import Path

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image

    from dm_ahr_vit.config import load_frozen, sha256_file

    v.reload()
    nv.reload()
    out = Path(OUT)
    rows = pd.read_csv(out / "point2_twenty_ham_val.csv")
    dc = load_frozen("dullrazor", "configs/dullrazor.json")
    sc = json.loads(Path("/new/reports/real_hair_validation/detector_retune.json").read_text())["config"]

    def kernel(length, angle):
        k = np.zeros((length, length), np.uint8)
        c = length // 2
        rad = np.deg2rad(angle)
        dx, dy = int(round(c * np.cos(rad))), int(round(c * np.sin(rad)))
        cv2.line(k, (c - dx, c - dy), (c + dx, c + dy), 1, 1)
        return k

    def detect(arr):
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        dark = np.zeros_like(gray)
        light = np.zeros_like(gray)
        for i in range(12):
            k = kernel(sc["kernel_length"], 180.0 * i / 12)
            dark = np.maximum(dark, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k))
            if sc.get("light_hair", True):
                light = np.maximum(light, cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k))
        mask = (dark > sc["blackhat_threshold"]).astype(np.uint8)
        if sc.get("light_hair", True):
            mask |= (light > sc["tophat_threshold"]).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros_like(mask)
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) >= sc["min_component_area"]:
                keep[lab == i] = 1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (sc["dilate_kernel"], sc["dilate_kernel"]))
        return cv2.dilate(keep, k, iterations=sc["dilate_iterations"])

    from dm_ahr_vit.hair.dullrazor import apply_dullrazor
    from dm_ahr_vit.diffusion.train import _resolve_manifest_path

    metrics = []
    panels = []
    for i, r in enumerate(rows.itertuples(index=False)):
        orig = np.asarray(Image.open(r.image).convert("RGB"))
        mask = detect(orig)
        out_img = apply_dullrazor(orig, mask, dc)
        lesion = np.array(Image.open(_resolve_manifest_path(r.mask)).convert("L")) > 127
        lesion = cv2.resize(lesion.astype(np.uint8), (orig.shape[1], orig.shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        diff = np.abs(out_img.astype(float) - orig.astype(float)).mean(axis=2)
        metrics.append({
            "i": i, "image_id": r.image_id, "dx": r.dx,
            "hair_coverage": float(mask.mean()),
            "lesion_fraction_changed_gt10": float((diff[lesion] > 10).mean()) if lesion.any() else float("nan"),
            "lesion_mean_change": float(diff[lesion].mean()) if lesion.any() else float("nan"),
            "all_mean_change": float(diff.mean()),
        })
        Image.fromarray(orig).save(out / f"p2_{i:02d}_before.png")
        Image.fromarray(out_img).save(out / f"p2_{i:02d}_after.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / f"p2_{i:02d}_hair_mask.png")
        small_o = cv2.resize(orig, (160, 120))
        small_a = cv2.resize(out_img, (160, 120))
        panels.append((r.image_id, small_o, small_a, lesion))

    pd.DataFrame(metrics).to_csv(out / "point2_dullrazor_lesion_change.csv", index=False)
    fig, axes = plt.subplots(5, 4, figsize=(12, 12))
    for ax, (name, before, after, _) in zip(axes.ravel(), panels):
        ax.imshow(np.concatenate([before, after], axis=0))
        ax.set_title(name, fontsize=7)
        ax.axis("off")
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(
        f"Frozen DullRazor: before (top) / after (bottom), {len(panels)} HAM10000 validation images\n"
        f"detector kernel={sc['kernel_length']}, blackhat={sc['blackhat_threshold']}, "
        f"tophat={sc['tophat_threshold']}, min_area={sc['min_component_area']}, "
        f"dilate_kernel={sc['dilate_kernel']}x{sc['dilate_kernel']} x{sc['dilate_iterations']}; "
        f"inpaint={dc['inpaint_method']} radius={dc['inpaint_radius']}, "
        f"mask_dilate={dc['mask_dilate_kernel']}x{dc['mask_dilate_kernel']} x{dc['mask_dilate_iterations']}",
        fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "point2_dullrazor_20_before_after.png", dpi=150)
    plt.close(fig)
    summary = {
        "n": len(panels),
        "detector_config_sha256": sha256_file("/new/reports/real_hair_validation/detector_retune.json"),
        "dullrazor_config_sha256": sha256_file("/root/proj/configs/dullrazor.json"),
        "detector": sc, "dullrazor": dc,
        "mean_lesion_fraction_changed_gt10": float(np.nanmean([m["lesion_fraction_changed_gt10"] for m in metrics])),
        "mean_lesion_change": float(np.nanmean([m["lesion_mean_change"] for m in metrics])),
        "note": "Lesion masks are the X1 tier (single-rater, FCN-initialised, dermatologist-corrected), not expert-traced.",
    }
    (out / "point2_summary.json").write_text(json.dumps(summary, indent=2))
    nv.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main():
    print("prepare:", prepare.remote(), flush=True)
    print("upstream compare:", upstream_compare.remote(), flush=True)
    print("dullrazor sheet:", dullrazor_sheet.remote(), flush=True)
