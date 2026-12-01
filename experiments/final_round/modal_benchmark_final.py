"""Small timing benchmark for the final round. No tuning, no test scoring."""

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
)


@app.function(image=image, gpu="A100-80GB", timeout=3600, volumes={"/vol": v, "/new": nv})
def bench() -> dict:
    import json
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image

    from dm_ahr_vit.config import load_config
    from dm_ahr_vit.diffusion import dmahr_adapter as ad
    from dm_ahr_vit.vit.model import build_model, load_checkpoint

    v.reload(); nv.reload()
    dev = "cuda"
    cfg = load_config("configs/dmahr.json")
    ad._ensure_path()
    net = ad.load_model(cfg, Path("/vol/data/raw/dmahr_weights/I725000_E1083_gen.pth"), device=dev)
    root = Path("/vol/data/raw/dermahair")
    names = []
    for c in ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"):
        for p in sorted((root / "Data_Skin_with_Hair" / c).glob("*.jpg")):
            if (root / "Data_Skin_without_Hair" / c / p.name).exists():
                names.append(p)
    imgs = [Image.open(p).convert("RGB") for p in names[:8]]

    def cond_tensors(images, mode):
        arr = []
        for im in images:
            x = im.convert("RGB").resize((128, 128), Image.Resampling.BICUBIC)
            if mode == "authors16":
                x = x.resize((16, 16), Image.Resampling.BICUBIC).resize((128, 128), Image.Resampling.BICUBIC)
            a = np.asarray(x, dtype=np.float32) / 127.5 - 1.0
            arr.append(a)
        return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous().to(dev)

    out = {}
    for mode in ("ours128", "authors16"):
        cond = cond_tensors(imgs, mode)
        t = time.time()
        ad.respaced_super_resolution(net, cond, steps=50, use_bf16=False, start_t=600, seed=42)
        torch.cuda.synchronize()
        out[f"dmahr_50step_{mode}_per8"] = time.time() - t
    cond = cond_tensors(imgs[:4], "ours128")
    t = time.time()
    net.super_resolution(cond, continous=False)
    torch.cuda.synchronize()
    out["dmahr_2000step_per4"] = time.time() - t

    # ViT forward on 96 images, one seed
    vcfg = load_config("configs/vit.json")
    model = build_model(pretrained=True).to(dev)
    load_checkpoint(Path("/vol/phase4/artifacts/checkpoints/vit/A_seed42/best.pt"), model, map_location=dev)
    model.eval()
    splits = pd.read_csv("/vol/phase4/data/manifests/splits.csv")
    ids = list(splits[splits["split"] == "test"].head(96)["image_id"])
    raw = Path("/vol/data/raw/isic_212/images")
    arr = []
    for iid in ids:
        im = Image.open(raw / f"{iid}.jpg").convert("RGB")
        im = im.resize((255, 255), Image.Resampling.BILINEAR).crop((15, 15, 239, 239))
        a = np.asarray(im, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        a = ((a - mean) / std).astype(np.float32)
        arr.append(a)
    x = torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous().to(dev)
    t = time.time()
    with torch.no_grad():
        for i in range(0, len(x), 32):
            model(x[i:i + 32])
    torch.cuda.synchronize()
    out["vit_forward_per96"] = time.time() - t

    p = Path("/new/reports/final_round/benchmark_final.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    nv.commit()
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main():
    print(bench.remote(), flush=True)
