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
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    v.reload(); nv.reload()
    out = Path(OUT); out.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv("/vol/phase4/data/manifests/synthetic_pairs_v2.csv")
    val = pairs[pairs["split"] == "val"]
    if len(val) == 0:  # v2 pairs were test-only; use the original val pairs with v2 fills if present
        val = pd.read_csv("/vol/data/manifests/synthetic_pairs.csv").query("split == 'val'")
    assert set(val["split"]) == {"val"}
    rows = []
    # For each val pair: original reference, hairy input, Cv2 fill, retuned mask
    items = []
    for r in val.itertuples(index=False):
        hp = Path(str(r.hairy_path).replace("/vol/", "/vol/"))
        rp = Path(str(r.reference_path))
        mp = Path(str(r.hair_mask_path))
        fill = Path("/vol/data/processed_v2/synth/val/cleaned_Cv2") / f"{r.image_id}.png"
        if not (hp.exists() and rp.exists() and fill.exists()):
            continue
        hairy = np.asarray(Image.open(hp).convert("RGB"))
        ref = np.asarray(Image.open(rp).convert("RGB"))
        fl = np.asarray(Image.open(fill).convert("RGB"))
        mask = np.asarray(Image.open(mp).convert("L")) if mp.exists() else None
        items.append((ref, hairy, fl, mask))
    if not items:
        return {"error": "no validation pairs with fills", "n": 0}
    for tau, dil in itertools.product((8, 16, 24, 32), (0, 1)):
        ps, ss, frac = [], [], []
        for ref, hairy, fl, mask in items:
            # resize ref/hairy to fill size for scoring, use retuned mask restricted to top
            fls = fl.shape[0]
            ref_s = np.asarray(Image.fromarray(ref).resize((fls, fls), Image.Resampling.BICUBIC))
            h_s = np.asarray(Image.fromarray(hairy).resize((fls, fls), Image.Resampling.BICUBIC))
            m_s = None
            if mask is not None:
                m_s = cv2.resize((mask > 127).astype(np.uint8), (fls, fls),
                                 interpolation=cv2.INTER_NEAREST)
            outp, info = pasteback(h_s, fl, tau=tau, dilate=dil, det_mask=m_s, refine_dilate=1)
            a = outp.astype(np.float64)/255; b = ref_s.astype(np.float64)/255
            ps.append(float(peak_signal_noise_ratio(b, a, data_range=1.0)))
            ss.append(float(structural_similarity(b, a, data_range=1.0, channel_axis=2, win_size=7)))
            frac.append(info["mask_fraction"])
        rows.append({"tau": tau, "dilate": dil, "n": len(items),
                     "psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)),
                     "mask_fraction": float(np.mean(frac))})
    df = pd.DataFrame(rows).sort_values("psnr", ascending=False)
    df.to_csv(out / "w2_val_grid.csv", index=False)
    best = df.iloc[0].to_dict()
    (out / "w2_frozen_params.json").write_text(json.dumps(best, indent=2))
    nv.commit()
    return {"n_val_pairs": len(items), "best": best}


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
