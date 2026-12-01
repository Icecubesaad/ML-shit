"""M3: XAI overlays (6 random + 6 failure test images, per arm) and rollout discard-ratio check."""

import modal

app = modal.App("dm-ahr-real-hair-validation")
v = modal.Volume.from_name("dmahr-vit-vol")
nv = modal.Volume.from_name("dm-ahr-real-hair-validation")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy==1.26.4", "pandas==2.2.3",
                 "pillow==11.0.0", "opencv-python-headless==4.10.0.84", "matplotlib==3.9.2")
    .env({"PYTHONPATH": "/root/proj/src", "PYTHONUNBUFFERED": "1",
          "DATA_ROOT": "/vol/data", "ARTIFACT_ROOT": "/vol/artifacts"})
    .add_local_dir("src", "/root/proj/src")
    .add_local_dir("configs", "/root/proj/configs")
)
OUT = "/new/reports/final_round"


@app.function(image=image, gpu="A100-80GB", timeout=86400, volumes={"/vol": v, "/new": nv})
def run() -> dict:
    import json
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from dm_ahr_vit.config import load_config
    from dm_ahr_vit.data.dataset import ArmDataset, build_transforms
    from dm_ahr_vit.data.masks import resolve
    from dm_ahr_vit.paths import isic_images_dir
    from dm_ahr_vit.vit.model import build_model, load_checkpoint
    from dm_ahr_vit.xai.batched import MultiLayerGradCAM, attention_rollout_batch, localization_scores
    from dm_ahr_vit.xai.geometry import mask_to_model_frame

    v.reload(); nv.reload()
    out = Path(OUT); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    cfg = load_config("configs/vit.json")
    frac = float(load_config("configs/sampling.json")["xai_top_fraction"])
    size = int(cfg["image_size"])
    splits = pd.read_csv("/vol/phase4/data/manifests/splits.csv")
    mm = pd.read_csv("/vol/phase4/data/manifests/mask_manifest_x1.csv")
    mm = mm[(mm["split"] == "test") & (mm["status"] == "ok")]
    ids = list(mm.head(200)["image_id"])
    mask_path = dict(zip(mm["image_id"], mm["mask_path"]))

    w5 = pd.read_csv(f"{OUT}/w5_xai_test.csv")
    rng = np.random.default_rng(20261201)
    random_ids = list(rng.choice(sorted(set(w5["image_id"])), size=6, replace=False))
    failure_ids = list(w5.sort_values("rollout_insert_auc")["image_id"].head(6))
    sel = sorted(set(random_ids) | set(failure_ids))

    arms = ("A", "B", "Astar", "Cv2")
    rows = []
    panels = []
    for arm in arms:
        model = build_model(pretrained=True).to(dev)
        load_checkpoint(Path(f"/vol/phase4/artifacts/checkpoints/vit/{arm}_seed42/best.pt"), model, map_location=dev)
        model.eval()
        ds = ArmDataset(arm, "test", splits, isic_images_dir(), Path("/vol/phase4/data/processed"),
                        build_transforms(cfg, train=False), image_ids=set(ids))
        id_at = list(ds.records["image_id"])
        stored = {}
        for iid in sel:
            stored[iid] = Image.open(ds._path(iid)).size
        for iid in sel:
            k = id_at.index(iid)
            x = ds[k]["image"][None].to(dev)
            m = mask_to_model_frame(Image.open(resolve(mask_path[iid])), stored[iid], size)
            with MultiLayerGradCAM(model, names=("patch_grid",)) as cam:
                maps, _ = cam(x)
            pg = np.asarray(maps["patch_grid"][0])
            pg = F.interpolate(torch.as_tensor(pg)[None, None], size=(size, size), mode="bilinear")[0, 0].numpy()
            for dr in (0.9, 0.0):
                roll14 = attention_rollout_batch(model, x, discard_ratio=dr)[0]
                roll = F.interpolate(torch.as_tensor(roll14)[None, None], size=(size, size),
                                     mode="bilinear")[0, 0].numpy()
                r = localization_scores(roll, m, frac)["recall"]
                rows.append({"arm": arm, "image_id": iid, "discard_ratio": dr, "rollout_recall": r,
                             "selection": "random" if iid in random_ids else "failure"})
                if dr == 0.9:
                    roll90 = roll
            panels.append((arm, iid, "random" if iid in random_ids else "failure",
                           ds[k]["image"].cpu().numpy().transpose(1, 2, 0), roll90, pg, m))
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(f"{OUT}/rollout_discard_ratio.csv", index=False)

    fig, axes = plt.subplots(len(panels), 4, figsize=(8, 1.8 * len(panels)))
    for i, (arm, iid, selname, img, roll, pg, m) in enumerate(panels):
        for j, (title, data) in enumerate((("original", img), ("rollout", roll),
                                          ("patch Grad-CAM", pg), ("lesion mask", m))):
            ax = axes[i, j]
            ax.imshow(data, cmap="gray" if data.ndim == 2 else None)
            ax.set_title(f"{arm} {iid} {selname}\n{title}", fontsize=6)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{OUT}/xai_overlay_final.png", dpi=200)
    plt.close(fig)
    summary = {"n_random": len(random_ids), "n_failure": len(failure_ids),
               "arms": list(arms), "discard_ratios": (0.9, 0.0),
               "selection": "random seed 20261201; failure = lowest rollout insertion AUC in w5_xai_test.csv",
               "figure": f"{OUT}/xai_overlay_final.png"}
    Path(f"{OUT}/xai_overlay_summary.json").write_text(json.dumps(summary, indent=2))
    nv.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main():
    print(run.remote(), flush=True)
