"""Final round pipeline (pre-registered in reports/prereg_final_round.md).

Validation only for all choices. Test scored once per frozen checkpoint.
W2: mask-restricted full-resolution paste-back using the retuned detector mask.
W3: hair-added test and hair-augmentation baseline.
W5: seed-averaged Grad-CAM, rollout, insertion/deletion, lesion-masking, off-centre.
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
                 "scipy==1.14.1", "matplotlib==3.9.2", "tqdm==4.67.1")
    .env({"PYTHONPATH": "/root/proj/src:/root/proj/scripts", "PYTHONUNBUFFERED": "1",
          "DATA_ROOT": "/vol/phase4/data", "ARTIFACT_ROOT": "/vol/phase4/artifacts",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("src", "/root/proj/src")
    .add_local_dir("scripts", "/root/proj/scripts")
    .add_local_dir("configs", "/root/proj/configs")
    .add_local_dir("third_party", "/root/proj/third_party")
)

OUT = "/new/reports/final_round"
SEEDS = (42, 123, 2026)


def _run(cmd):
    import os, subprocess, time, sys
    env = os.environ.copy()
    t0 = time.time()
    p = subprocess.run([sys.executable] + cmd, cwd="/root/proj", env=env,
                       capture_output=True, text=True)
    sec = round(time.time() - t0, 1)
    print("CMD", cmd, "exit", p.returncode, "sec", sec, flush=True)
    print((p.stdout + p.stderr)[-900:], flush=True)
    return {"exit": p.returncode, "seconds": sec}


@app.function(image=image, cpu=4, memory=16384, timeout=3600, volumes={"/vol": v, "/new": nv})
def w2_tune() -> dict:
    """Validation-only grid for mask-restricted paste-back with the retuned detector mask."""
    import itertools, json
    from pathlib import Path
    import cv2, numpy as np, pandas as pd
    from PIL import Image

    from dm_ahr_vit.hair.pasteback import pasteback

    v.reload(); nv.reload()
    out = Path(OUT); out.mkdir(parents=True, exist_ok=True)
    # Validation REAL photos only: original (full resolution), 128 px Cv2 fill, retuned mask.
    # Fidelity proxies on validation sources: fraction of original pixels preserved, mask size,
    # and lesion-mask pixel change. No test data is read here.
    splits = pd.read_csv("/vol/data/manifests_v2/splits.csv")
    val_ids = splits[splits["split"] == "val"]["image_id"].tolist()[:120]
    masks = pd.read_csv("/vol/data/manifests/mask_manifest_x1.csv")
    masks = masks[masks["split"] == "val"]
    lesion_of = dict(zip(masks["image_id"], masks["mask_path"]))
    grid_rows = []
    for iid in val_ids:
        orig = Path(f"/vol/data/raw/isic_212/images/{iid}.jpg")
        fill = Path("/vol/data/processed_v2/Cv2") / f"{iid}.png"
        mask = Path("/vol/data/processed_v2/hair_masks") / f"{iid}.png"
        if not (orig.exists() and fill.exists() and mask.exists()):
            continue
        O = np.asarray(Image.open(orig).convert("RGB"))
        F = np.asarray(Image.open(fill).convert("RGB"))
        M = np.asarray(Image.open(mask).convert("L"))
        if iid in lesion_of:
            L = Path(str(lesion_of[iid]))
        grid_rows.append((iid, O, F, M, L if iid in lesion_of else None))
    if not grid_rows:
        return {"error": "no validation images with fills and masks", "n": 0}
    settings = []
    for tau, dil in itertools.product((8, 16, 24, 32), (0, 1)):
        same, mf, lesion_changed = [], [], []
        for iid, O, F, M, L in grid_rows:
            fls = 128
            Fs = np.asarray(Image.fromarray(F).resize((fls, fls), Image.Resampling.BICUBIC))
            Ms = cv2.resize((M > 127).astype(np.uint8), (fls, fls),
                            interpolation=cv2.INTER_NEAREST)
            outp, info = pasteback(np.asarray(Image.fromarray(O).resize((fls, fls),
                                   Image.Resampling.BICUBIC)), Fs, tau=tau, dilate=dil,
                                   det_mask=Ms, refine_dilate=1)
            mf.append(info["mask_fraction"])
            # fidelity proxy: share of original pixels unchanged in the fill domain
            small = np.asarray(Image.fromarray(O).resize((fls, fls), Image.Resampling.BICUBIC))
            same.append(float((np.abs(outp.astype(int)-small.astype(int)).max(axis=2) == 0).mean()))
            if L is not None and L.exists():
                lm = np.asarray(Image.open(L).convert("L"))
                lm = cv2.resize((lm > 127).astype(np.uint8), (fls, fls),
                                interpolation=cv2.INTER_NEAREST)
                lesion_changed.append(float((np.abs(outp.astype(int)-small.astype(int)).max(axis=2) > 10)[lm].mean()))
        settings.append({"tau": tau, "dilate": dil, "n": len(grid_rows),
                         "unchanged_fraction": float(np.mean(same)),
                         "mask_fraction": float(np.mean(mf)),
                         "lesion_changed": float(np.mean(lesion_changed)) if lesion_changed else float("nan")})
    df = pd.DataFrame(settings)
    # Choose highest unchanged fraction (most faithful), tie-break smaller mask.
    df = df.sort_values(["unchanged_fraction", "mask_fraction"], ascending=[False, True])
    df.to_csv(out / "w2_val_grid.csv", index=False)
    best = df.iloc[0].to_dict()
    (out / "w2_frozen_params.json").write_text(json.dumps(best, indent=2))
    nv.commit()
    return {"n_val_images": len(grid_rows), "best": best}


@app.function(image=image, cpu=1, memory=2048, timeout=600, volumes={"/vol": v, "/new": nv})
def check_files() -> dict:
    from pathlib import Path
    v.reload(); nv.reload()
    return {
        "cv2_fills": len(list(Path("/vol/data/processed_v2/Cv2").glob("*.png"))),
        "retuned_masks": len(list(Path("/vol/data/processed_v2/hair_masks").glob("*.png"))),
        "vit_ckpts": len(list(Path("/vol/phase4/artifacts/checkpoints/vit").iterdir())),
    }


@app.local_entrypoint()
def main():
    print("files:", check_files.remote(), flush=True)
    print("w2 tune:", w2_tune.remote(), flush=True)
