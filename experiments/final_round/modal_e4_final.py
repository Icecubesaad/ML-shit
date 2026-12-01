"""E4: exploratory hair-added classification on all 1,502 test images. No retraining."""

import modal

app = modal.App("dm-ahr-real-hair-validation")
v = modal.Volume.from_name("dmahr-vit-vol")
nv = modal.Volume.from_name("dm-ahr-real-hair-validation")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy==1.26.4", "pandas==2.2.3",
                 "pillow==11.0.0", "opencv-python-headless==4.10.0.84", "scikit-image==0.24.0",
                 "scikit-learn==1.5.2", "tqdm==4.67.1")
    .env({"PYTHONPATH": "/root/proj/src", "PYTHONUNBUFFERED": "1",
          "DATA_ROOT": "/vol/data", "ARTIFACT_ROOT": "/vol/artifacts"})
    .add_local_dir("src", "/root/proj/src")
    .add_local_dir("configs", "/root/proj/configs")
    .add_local_dir("third_party", "/root/proj/third_party")
)
OUT = "/new/reports/final_round/e4"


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
    from torch.utils.data import DataLoader

    from dm_ahr_vit.config import CLASSES, load_config
    from dm_ahr_vit.data.dataset import ArmDataset, build_transforms, collate
    from dm_ahr_vit.data.synthetic_hair import render_hair
    from dm_ahr_vit.diffusion import dmahr_adapter as ad
    from dm_ahr_vit.hair.dullrazor import apply_dullrazor
    from dm_ahr_vit.hair.screening import detect_hair
    from dm_ahr_vit.vit.metrics import classification_metrics
    from dm_ahr_vit.vit.model import build_model, load_checkpoint

    v.reload(); nv.reload()
    root = Path(OUT); root.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    vcfg = load_config("configs/vit.json")
    dcfg = load_config("configs/dmahr.json")
    det = json.loads(Path("/new/reports/real_hair_validation/detector_retune.json").read_text())["config"]
    screen = load_config("configs/hair_screen.json")
    screen.update({k: det[k] for k in ("kernel_length", "blackhat_threshold", "tophat_threshold",
                                       "min_component_area", "dilate_kernel", "dilate_iterations",
                                       "light_hair") if k in det})
    dull_cfg = load_config("configs/dullrazor.json")
    splits = pd.read_csv("/vol/phase4/data/manifests/splits.csv")
    test = splits[splits["split"] == "test"].reset_index(drop=True)
    ids = list(test["image_id"])
    assert len(ids) == 1502, len(ids)
    raw = Path("/vol/data/raw/isic_212/images")
    timings = {}

    def hard_render(img_rgb, iid, seed):
        rr = np.random.default_rng(seed + 70000)
        arr = np.array(img_rgb)
        h, w = arr.shape[:2]
        for _ in range(int(rr.integers(18, 34))):
            x0, y0 = int(rr.integers(0, w)), int(rr.integers(0, h))
            length = int(rr.integers(60, 300)); ang = rr.uniform(0, 2 * np.pi)
            x1 = int(np.clip(x0 + length * np.cos(ang), 0, w - 1))
            y1 = int(np.clip(y0 + length * np.sin(ang), 0, h - 1))
            thick = int(rr.integers(1, 4))
            col = (tuple(int(x) for x in rr.integers(170, 235, size=3)) if rr.random() < 0.22
                   else (lambda g: (g, int(g * 0.85), int(g * 0.7)))(int(rr.integers(20, 100))))
            cv2.line(arr, (x0, y0), (x1, y1), col, thick, cv2.LINE_AA)
        return Image.fromarray(arr)

    # Render and clean. Stored geometry: hairy/DullRazor at 600x450; DM-AHR-rebuilt at 128x128.
    t0 = time.time()
    inputs = {}
    for renderer in ("standard", "hard"):
        hairy_dir = root / renderer / "hairy"
        dull_dir = root / renderer / "dullrazor"
        cv2_dir = root / renderer / "dmahr_rebuilt"
        for d in (hairy_dir, dull_dir, cv2_dir):
            d.mkdir(parents=True, exist_ok=True)
        for iid in ids:
            base = Image.open(raw / f"{iid}.jpg").convert("RGB")
            if renderer == "standard":
                h = render_hair(base, iid, 7000)[0]
            else:
                seed = int(hashlib.sha256(f"{iid}:hard".encode()).hexdigest()[:8], 16)
                h = hard_render(base, iid, seed)
            h.save(hairy_dir / f"{iid}.png")
            arr = np.asarray(h)
            mask, _ = detect_hair(arr, screen)
            cleaned = apply_dullrazor(arr, mask, dull_cfg)
            Image.fromarray(cleaned).save(dull_dir / f"{iid}.png")
        inputs[renderer] = {"hairy": hairy_dir, "dullrazor": dull_dir}
    timings["render_and_dullrazor"] = time.time() - t0

    ad._ensure_path()
    cv2net = ad.load_model(dcfg, Path("/vol/artifacts/exports/diffusion/cv2_sampler_dmahr_v2_final_gen.pth"), device=dev)
    t0 = time.time()
    for renderer in ("standard", "hard"):
        src = [Image.open(root / renderer / "hairy" / f"{i}.png").convert("RGB") for i in ids]
        dst = root / renderer / "dmahr_rebuilt"
        for start in range(0, len(ids), 32):
            ims, _ = ad.clean_batch(cv2net, src[start:start + 32], dcfg, device=dev,
                                    respaced=True, num_timesteps=50, start_t=600,
                                    use_bf16=False, seed=42)
            for iid, im in zip(ids[start:start + 32], ims):
                im.save(dst / f"{iid}.png")
    timings["cv2_clean"] = time.time() - t0

    # Classify with eight frozen Orig checkpoints.
    seeds = (42, 123, 2026, 7, 11, 17, 23, 31)
    tf = build_transforms(vcfg, train=False)
    pred_rows = []
    metric_rows = []
    for seed in seeds:
        model = build_model(pretrained=True).to(dev)
        load_checkpoint(Path(f"/vol/phase4/artifacts/checkpoints/vit/A_seed{seed}/best.pt"),
                        model, map_location=dev)
        model.eval()
        for renderer in ("standard", "hard"):
            for kind in ("hairy", "dullrazor", "dmahr_rebuilt"):
                ds = ArmDataset(kind, "test", splits, "/vol/data/raw/isic_212/images",
                                root / renderer, tf)
                loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate)
                rows = []
                with torch.no_grad():
                    for batch in loader:
                        x = batch["image"].to(dev)
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                            logits = model(x)
                        prob = torch.softmax(logits.float(), 1).cpu().numpy()
                        pred = prob.argmax(1)
                        for i, iid in enumerate(batch["image_id"]):
                            rows.append({"image_id": iid, "group_id": batch["group_id"][i],
                                         "label": batch["dx"][i], "pred": CLASSES[int(pred[i])],
                                         "confidence": float(prob[i].max())})
                df = pd.DataFrame(rows)
                df["seed"] = seed; df["renderer"] = renderer; df["input"] = kind
                pred_rows.append(df)
                y_true = np.array([CLASSES.index(x) for x in df["label"]])
                y_pred = np.array([CLASSES.index(x) for x in df["pred"]])
                m = classification_metrics(y_true, y_pred)
                metric_rows.append({"seed": seed, "renderer": renderer, "input": kind,
                                    "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                                    "n": m["n"]})
        del model
        torch.cuda.empty_cache()
    timings["vit_forward"] = time.time() - t0 - timings["cv2_clean"]
    preds = pd.concat(pred_rows, ignore_index=True)
    preds.to_csv(root / "e4_predictions.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(root / "e4_per_seed_metrics.csv", index=False)
    summ = metrics.groupby(["renderer", "input"])["macro_f1"].agg(["mean", "std", "min", "max"]).reset_index()
    summ.to_csv(root / "e4_summary.csv", index=False)
    result = {"n_test": len(ids), "seeds": list(seeds), "renderers": ("standard", "hard"),
              "inputs": ("hairy", "dullrazor", "dmahr_rebuilt"),
              "geometry": "hairy and DullRazor stored 600x450; DM-AHR-rebuilt stored 128x128 (squash), so model frame coverage is 57.9% vs 77.2%",
              "mean_macro_f1": {f"{r}_{i}": float(v) for (r, i), v in
                                summ.set_index(["renderer", "input"])["mean"].to_dict().items()},
              "timings": timings}
    (root / "e4_summary.json").write_text(json.dumps(result, indent=2))
    nv.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.local_entrypoint()
def main():
    print(run.remote(), flush=True)
