"""Inference-only diagnostics and figure rebuild for the final paper fixes.

(1) gradcam_cause: per-image border diagnosis on 12 validation images (arm A, seed 42).
(2) fig6_hairflagged: 20 randomly selected hair-flagged validation images with frozen
    retuned-DullRazor before/after panels.

No training, no checkpoint changes, no test data.
"""

import modal

app = modal.App("dm-ahr-real-hair-validation")
v = modal.Volume.from_name("dmahr-vit-vol")
nv = modal.Volume.from_name("dm-ahr-real-hair-validation")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy==1.26.4", "pandas==2.2.3",
                 "pillow==11.0.0", "opencv-python-headless==4.10.0.84", "scikit-image==0.24.0",
                 "matplotlib==3.9.2", "tqdm==4.67.1")
    .env({"PYTHONPATH": "/root/proj/src", "PYTHONUNBUFFERED": "1",
          "DATA_ROOT": "/vol/data", "ARTIFACT_ROOT": "/vol/artifacts",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("src", "/root/proj/src")
    .add_local_dir("configs", "/root/proj/configs")
    .add_local_dir("third_party", "/root/proj/third_party")
)
FR = "/new/reports/final_round"
CE = "/new/reports/client_evidence"


@app.function(image=image, gpu="A100-80GB", timeout=86400, volumes={"/vol": v, "/new": nv})
def gradcam_cause() -> dict:
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image

    from dm_ahr_vit.config import load_config, sha256_file
    from dm_ahr_vit.data.dataset import ArmDataset, build_transforms
    from dm_ahr_vit.data.masks import resolve
    from dm_ahr_vit.paths import isic_images_dir
    from dm_ahr_vit.vit.model import build_model, load_checkpoint
    from dm_ahr_vit.xai.batched import MultiLayerGradCAM, localization_scores
    from dm_ahr_vit.xai.geometry import mask_to_model_frame

    v.reload(); nv.reload()
    out = Path(FR); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/vit.json")
    frac = float(load_config("configs/sampling.json")["xai_top_fraction"])
    size = int(cfg["image_size"])
    grid = size // 16
    ring = 24
    dev = "cuda"
    ckpt = Path("/vol/phase4/artifacts/checkpoints/vit/A_seed42/best.pt")
    splits = pd.read_csv("/vol/phase4/data/manifests/splits.csv")
    mm = pd.read_csv("/vol/phase4/data/manifests/mask_manifest_x1.csv")
    mm = mm[mm["status"] == "ok"]
    mask_path = dict(zip(mm["image_id"], mm["mask_path"]))
    ids = list(splits[splits["split"] == "val"].head(12)["image_id"])

    model = build_model(pretrained=True).to(dev)
    load_checkpoint(ckpt, model, map_location=dev)
    model.eval()
    ds = ArmDataset("A", "val", splits, isic_images_dir(),
                    Path("/vol/phase4/data/processed"), build_transforms(cfg, train=False),
                    image_ids=set(ids))
    id_at = list(ds.records["image_id"])
    assert set(id_at) == set(ids), (len(id_at), len(ids))
    stored = {}
    for iid in ids:
        with Image.open(ds._path(iid)) as fh:
            stored[iid] = fh.size
    masks = {}
    for iid in ids:
        with Image.open(resolve(mask_path[iid])) as fh:
            masks[iid] = mask_to_model_frame(fh, stored[iid], size)

    def upsample(a):
        import torch.nn.functional as F
        t = torch.as_tensor(np.asarray(a), dtype=torch.float32)[None, None]
        return F.interpolate(t, size=(size, size), mode="bilinear",
                             align_corners=False)[0, 0].numpy()

    def edge_share(m):
        threshold = np.sort(m.ravel())[int((1 - frac) * m.size)]
        r, c = np.nonzero(m >= threshold)
        in_ring = (r < ring) | (r >= size - ring) | (c < ring) | (c >= size - ring)
        return float(in_ring.mean()) if len(r) else float("nan")

    def zero_hook(module, inp, out):  # zero outer token row/col at last ln_1
        b, n, c = out.shape
        t = out[:, 1:, :].reshape(b, grid, grid, c).clone()
        t[:, 0, :, :] = 0; t[:, -1, :, :] = 0; t[:, :, 0, :] = 0; t[:, :, -1, :] = 0
        z = out.clone(); z[:, 1:, :] = t.reshape(b, n - 1, c)
        return z

    rows = []
    layer = model.encoder.layers[-1].ln_1
    for iid in ids:
        x = ds[id_at.index(iid)]["image"][None].to(dev)
        act = {}
        h = layer.register_forward_hook(lambda m, inp, out: act.__setitem__("t", out.detach()))
        logits = model(x); h.remove()
        t = act["t"][:, 1:, :][0].cpu().numpy()
        norms = np.linalg.norm(t, axis=-1).reshape(grid, grid)
        outer = np.concatenate([norms[0], norms[-1], norms[:, 0], norms[:, -1]])
        inner = norms[1:-1, 1:-1]
        token_outlier = bool(outer.max() > inner.mean() + 3 * inner.std())

        with MultiLayerGradCAM(model) as cam:
            maps, _ = cam(x)
        base14 = np.asarray(maps["last_ln1"][0])
        alt14 = np.asarray(maps["patch_grid"][0])
        base, alt = upsample(base14), upsample(alt14)
        recall0 = localization_scores(base, masks[iid], frac)["recall"]
        es0 = edge_share(base); es_alt = edge_share(alt)

        hz = layer.register_forward_hook(zero_hook)
        with MultiLayerGradCAM(model, names=("last_ln1",)) as cam2:
            maps2, _ = cam2(x)
        hz.remove()
        mod = upsample(np.asarray(maps2["last_ln1"][0]))
        recall1 = localization_scores(mod, masks[iid], frac)["recall"]
        es1 = edge_share(mod)

        def ratio(a):
            e = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
            c = np.concatenate([a[1:-1, 1:-1].ravel(), a[1:-1, 1:-1].ravel()])
            return float(e.mean() / (c.mean() + 1e-9))

        rows.append({
            "image_id": iid,
            "edge_share_ln1": es0, "edge_dominated_ln1": bool(es0 > 0.50),
            "edge_share_patch": es_alt, "edge_dominated_patch": bool(es_alt > 0.50),
            "token_outlier": token_outlier,
            "outer_token_max": float(outer.max()), "inner_token_mean": float(inner.mean()),
            "inner_token_sd": float(inner.std()),
            "artefact_recall_before": recall0, "artefact_recall_after": recall1,
            "recall_delta": float(recall1 - recall0),
            "edge_share_after_zero": es1, "edge_share_delta": float(es1 - es0),
            "artefact_supported": bool(abs(recall1 - recall0) <= 0.05 and es0 - es1 >= 0.10),
            "ratio_ln1": ratio(base14), "ratio_patch": ratio(alt14),
            "alt_less_edge": bool(ratio(alt14) < ratio(base14)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "gradcam_cause_per_image.csv", index=False)
    s = {
        "n": int(len(df)), "checkpoint_sha256": sha256_file(str(ckpt)),
        "top_fraction": frac, "edge_ring_px": ring,
        "edge_dominated_ln1": int(df["edge_dominated_ln1"].sum()),
        "edge_dominated_patch": int(df["edge_dominated_patch"].sum()),
        "token_norm_outliers": int(df["token_outlier"].sum()),
        "artefact_supported": int(df["artefact_supported"].sum()),
        "alt_less_edge": int(df["alt_less_edge"].sum()),
        "mean_edge_share_ln1": float(df["edge_share_ln1"].mean()),
        "mean_edge_share_patch": float(df["edge_share_patch"].mean()),
        "mean_edge_share_after_zero": float(df["edge_share_after_zero"].mean()),
        "mean_recall_delta": float(df["recall_delta"].mean()),
        "cause_criterion_met": bool(int(df["edge_dominated_ln1"].sum()) >= 6 and
                                    int(df["token_outlier"].sum()) >= 6 and
                                    int(df["artefact_supported"].sum()) >= 6),
    }
    (out / "gradcam_cause_summary.json").write_text(json.dumps(s, indent=2))
    nv.commit()
    print(json.dumps(s, indent=2), flush=True)
    return s


@app.function(image=image, cpu=4, memory=16384, timeout=3600, volumes={"/vol": v, "/new": nv})
def fig6_hairflagged() -> dict:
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

    v.reload(); nv.reload()
    out = Path(CE); out.mkdir(parents=True, exist_ok=True)
    fr = Path(FR); fr.mkdir(parents=True, exist_ok=True)
    scr = pd.read_csv("/vol/data/manifests_v2/hair_screening.csv")
    pool = scr[(scr["split"] == "val") & (scr["hair_present"])].sort_values("image_id")
    rng = np.random.default_rng(20261130)
    sel = pool.iloc[rng.choice(len(pool), size=20, replace=False)].sort_values("image_id")
    sel.to_csv(fr / "fig6_selection.csv", index=False)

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
        dark = np.zeros_like(gray); light = np.zeros_like(gray)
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

    panels = []
    for r in sel.itertuples(index=False):
        p = Path("/vol/data/raw/isic_212/images") / f"{r.image_id}.jpg"
        orig = np.asarray(Image.open(p).convert("RGB"))
        mask = detect(orig)
        cleaned = apply_dullrazor(orig, mask, dc)
        panels.append((r.image_id, cv2.resize(orig, (160, 120)),
                       cv2.resize(cleaned, (160, 120)), float(mask.mean())))
    fig, axes = plt.subplots(5, 4, figsize=(12, 12))
    for ax, (name, before, after, cov) in zip(axes.ravel(), panels):
        ax.imshow(np.concatenate([before, after], axis=0))
        ax.set_title(f"{name} cov={cov:.2f}", fontsize=7)
        ax.axis("off")
    fig.suptitle("Frozen retuned DullRazor: before (top) / after (bottom)\n"
                 "20 hair-flagged validation images, seed 20261130", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = out / "fig6_dullrazor_hairflagged_20.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    summary = {"n": len(panels), "selection_seed": 20261130,
               "pool_hair_present_val": int(len(pool)),
               "image_ids": [x[0] for x in panels],
               "dullrazor_config_sha256": sha256_file("/root/proj/configs/dullrazor.json"),
               "detector_config_sha256": json.loads(
                   Path("/new/reports/real_hair_validation/detector_retune.json").read_text())["config_sha256"],
               "figure": str(p)}
    (fr / "fig6_summary.json").write_text(json.dumps(summary, indent=2))
    nv.commit()
    print(json.dumps({k: summary[k] for k in ("n", "selection_seed", "pool_hair_present_val")}, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main():
    print("gradcam:", gradcam_cause.remote(), flush=True)
    print("fig6:", fig6_hairflagged.remote(), flush=True)
