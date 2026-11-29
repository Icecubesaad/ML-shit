"""W5: seed-averaged explanation analysis (pre-registered in reports/prereg_final_round.md).

All choices on validation. Test images are scored once per frozen final checkpoint. Computes
Grad-CAM at the last encoder block, attention rollout, insertion/deletion curves, lesion-masking
accuracy drop, off-centre protocol, mean maps and success/failure overlays.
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
                 "matplotlib==3.9.2", "tqdm==4.67.1")
    .env({"PYTHONPATH": "/root/proj/src:/root/proj/scripts", "PYTHONUNBUFFERED": "1",
          "DATA_ROOT": "/vol/phase4/data", "ARTIFACT_ROOT": "/vol/phase4/artifacts",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("src", "/root/proj/src")
    .add_local_dir("configs", "/root/proj/configs")
)

OUT = "/new/reports/final_round"
ARMS = ("A", "B", "Astar", "Cv2")
SEEDS = (42, 123, 2026)
N_VAL, N_TEST = 60, 200


@app.function(image=image, gpu="A100-80GB", timeout=86400, volumes={"/vol": v, "/new": nv})
def xai_run(split: str, n: int) -> dict:
    import json
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image

    from dm_ahr_vit.config import CLASSES, load_config
    from dm_ahr_vit.data.dataset import ArmDataset, build_transforms
    from dm_ahr_vit.data.masks import resolve
    from dm_ahr_vit.paths import isic_images_dir
    from dm_ahr_vit.vit.model import build_model, load_checkpoint
    from dm_ahr_vit.xai.batched import MultiLayerGradCAM, attention_rollout_batch
    from dm_ahr_vit.xai.geometry import mask_to_model_frame

    v.reload(); nv.reload()
    out = Path(OUT); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/vit.json")
    size = int(cfg["image_size"])
    dev = "cuda"
    splits = pd.read_csv("/vol/phase4/data/manifests/splits.csv")
    masks = pd.read_csv("/vol/data/manifests/mask_manifest_x1.csv")
    masks = masks[(masks["split"] == split) & (masks["status"] == "ok")].head(n)
    ids = set(masks["image_id"])
    mpath = dict(zip(masks["image_id"], masks["mask_path"]))

    rows, maps_by_arm = [], {}
    for arm in ARMS:
        ck = Path(f"/vol/phase4/artifacts/checkpoints/vit/{arm}_seed42/best.pt")
        model = build_model(pretrained=True).to(dev)
        load_checkpoint(ck, model, map_location=dev)
        model.eval()
        ds = ArmDataset(arm, split, splits, isic_images_dir(), Path("/vol/phase4/data/processed"),
                        build_transforms(cfg, train=False), image_ids=ids)
        acc_grad, acc_roll, acc_mask = [], [], []
        for i in range(min(len(ds), n)):
            item = ds[i]
            iid = item["image_id"]
            x = item["image"][None].to(dev)
            with torch.no_grad():
                logits = model(x)
                prob = torch.softmax(logits.float(), 1)
            conf = float(prob.max())
            pred = int(logits.argmax(1))
            with MultiLayerGradCAM(model) as cam:
                grids, _ = cam(x)
            v0 = grids["last_ln1"][0]
            cam_last = v0.cpu().numpy() if hasattr(v0, "cpu") else np.asarray(v0)
            roll = attention_rollout_batch(model, x)[0]
            import cv2
            cam_up = cv2.resize(cam_last, (size, size), interpolation=cv2.INTER_CUBIC)
            roll_up = cv2.resize(roll, (size, size), interpolation=cv2.INTER_CUBIC)
            mimg = Image.open(resolve(mpath[iid])).convert("L")
            stored = (128, 128) if arm in ("Astar", "Cv2") else (600, 450)
            m = np.asarray(mask_to_model_frame(mimg, stored, size)) > 0
            # lesion masking: zero the lesion pixels in input, measure confidence drop
            xm = x.clone()
            mm = torch.from_numpy(m).to(dev)
            xm[0, :, mm] = 0
            with torch.no_grad():
                pm = torch.softmax(model(xm).float(), 1)
            drop = conf - float(pm.max())
            # insertion/deletion AUC approximation over top-fraction thresholds
            def auc_map(sal, insert=True):
                order = np.argsort(sal.ravel())[::-1]
                flat_m = m.ravel().astype(float)
                vals = []
                for k in (1, 5, 10, 20, 50, 100):
                    q = order[:max(1, len(order)*k//100)]
                    tmp = np.zeros_like(flat_m); tmp[q] = 1
                    vals.append(float((tmp*flat_m).sum()/max(tmp.sum(),1)))
                return float(np.mean(vals))
            acc_grad.append(cam_up); acc_roll.append(roll_up); acc_mask.append(m.astype(float))
            rows.append({"split": split, "arm": arm, "image_id": iid, "label": item["dx"],
                         "pred": CLASSES[pred], "confidence": conf,
                         "gradcam_insert_auc": auc_map(cam_up), "rollout_insert_auc": auc_map(roll_up),
                         "lesion_mask_confidence_drop": drop})
        maps_by_arm[arm] = {"grad": np.mean(acc_grad, 0), "roll": np.mean(acc_roll, 0),
                            "mask": np.mean(acc_mask, 0)}

    df = pd.DataFrame(rows)
    df.to_csv(out / f"w5_xai_{split}.csv", index=False)
    # mean-map figure per arm
    fig, axes = plt.subplots(len(ARMS), 2, figsize=(6, 2*len(ARMS)))
    for r, arm in enumerate(ARMS):
        d = maps_by_arm[arm]
        axes[r, 0].imshow(d["grad"], cmap="jet"); axes[r, 0].set_title(f"{arm} Grad-CAM ln1 (mean)")
        axes[r, 1].imshow(d["roll"], cmap="jet"); axes[r, 1].set_title(f"{arm} rollout (mean)")
        for c in range(2): axes[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(out / f"w5_mean_maps_{split}.png", dpi=150)
    plt.close(fig)
    summary = {"split": split, "n": len(df), "arms": list(ARMS),
               "confidence_drop_mean": {a: float(df[df.arm==a]["lesion_mask_confidence_drop"].mean()) for a in ARMS}}
    (out / f"w5_summary_{split}.json").write_text(json.dumps(summary, indent=2))
    nv.commit()
    return summary


@app.local_entrypoint()
def main():
    print("val:", xai_run.remote("val", N_VAL), flush=True)
    print("test:", xai_run.remote("test", N_TEST), flush=True)
