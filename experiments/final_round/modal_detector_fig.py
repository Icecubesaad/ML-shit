"""E5 detector threshold sweep and Fig. 7 rebuild (CPU only)."""

import modal

app = modal.App("dm-ahr-real-hair-validation")
nv = modal.Volume.from_name("dm-ahr-real-hair-validation")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("numpy==1.26.4", "pandas==2.2.3", "pillow==11.0.0",
                 "opencv-python-headless==4.10.0.84", "matplotlib==3.9.2")
    .env({"PYTHONPATH": "/root/proj/src"})
    .add_local_dir("src", "/root/proj/src")
    .add_local_dir("configs", "/root/proj/configs")
)
OUT = "/new/reports/final_round"


@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/new": nv})
def run() -> dict:
    import json
    from pathlib import Path

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image

    from dm_ahr_vit.config import load_config
    from dm_ahr_vit.hair.screening import detect_hair

    nv.reload()
    sp = pd.read_csv("/new/reports/real_hair_validation/detector_split.csv")
    det = json.loads(Path("/new/reports/real_hair_validation/detector_retune.json").read_text())
    cfg = load_config("configs/hair_screen.json")
    chosen = det["config"]
    cfg.update({k: chosen[k] for k in ("kernel_length", "blackhat_threshold", "tophat_threshold",
                                       "min_component_area", "dilate_kernel", "dilate_iterations",
                                       "light_hair")})
    tune = sp[sp["phase"] == "TUNE"].reset_index(drop=True)
    rows = []
    for cov in (0.01, 0.04, 0.08, 0.12, 0.20):
        c = dict(cfg); c["coverage_threshold"] = cov
        tp = fp = tn = fn = 0
        dice = []
        for _, r in tune.iterrows():
            ipath = str(r["image"]).replace("/vol/data", "/new/data")
            mpath = str(r["mask"]).replace("/vol/data", "/new/data")
            arr = np.asarray(Image.open(ipath).convert("RGB"))
            ann = np.asarray(Image.open(mpath).convert("L")) > 127
            pred_mask, st = detect_hair(arr, c)
            pred = bool(st["coverage"] >= cov)
            gt = bool(r.gt_hair_present)
            if pred and gt: tp += 1
            elif pred and not gt: fp += 1
            elif not pred and gt: fn += 1
            else: tn += 1
            inter = np.logical_and(pred_mask.astype(bool), ann).sum()
            d = 2 * inter / (pred_mask.sum() + ann.sum() + 1e-9)
            dice.append(float(d))
        sens = tp / (tp + fn) if tp + fn else float("nan")
        spec = tn / (tn + fp) if tn + fp else float("nan")
        rows.append({"coverage_threshold": cov, "sensitivity": sens,
                     "specificity": spec, "pixel_dice": float(np.mean(dice)),
                     "balanced_accuracy": (sens + spec) / 2, "n_tune": len(tune)})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(f"{OUT}/e5_threshold_sweep.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweep["coverage_threshold"], sweep["sensitivity"], marker="o", label="sensitivity")
    ax.plot(sweep["coverage_threshold"], sweep["specificity"], marker="s", label="specificity")
    ax.plot(sweep["coverage_threshold"], sweep["pixel_dice"], marker="^", label="pixel Dice")
    ax.axvline(0.12, color="k", linestyle="--", linewidth=1, label="chosen 0.12")
    ax.set_xlabel("Coverage threshold"); ax.set_ylabel("Value")
    ax.set_title("Detector operating point (197 tuning images)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/e5_threshold_sweep.png", dpi=300)
    plt.close(fig)

    # Fig. 7: four images, original / dataset annotation / detector mask / overlay
    ids = ["ISIC_0000004", "ISIC_0000022", "ISIC_0000032", "ISIC_0000042"]
    panels = []
    for iid in ids:
        r = sp[sp["image_id"] == iid].iloc[0]
        arr = np.asarray(Image.open(str(r["image"]).replace("/vol/data", "/new/data")).convert("RGB"))
        ann = np.asarray(Image.open(str(r["mask"]).replace("/vol/data", "/new/data")).convert("L")) > 127
        pred, _ = detect_hair(arr, cfg)
        overlay = arr.copy()
        overlay[pred.astype(bool)] = (255, 0, 0)
        for title, im in (("original", arr), ("dataset annotation", ann),
                          ("detector mask", pred), ("detector overlay", overlay)):
            panels.append((iid, title, im))
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for ax, (iid, title, im) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(f"{iid}\n{title}", fontsize=8); ax.axis("off")
    fig.suptitle("Dataset annotation masks are not detector output (retuned detector shown for comparison)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{OUT}/fig7_detector_vs_annotation.png", dpi=300)
    plt.close(fig)
    result = {"n_tune": len(tune), "sweep": sweep.to_dict("records"),
              "chosen": 0.12, "fig7_ids": ids,
              "finding": "The published contact-sheet masks are dataset annotations; detector masks are shown alongside."}
    Path(f"{OUT}/e5_summary.json").write_text(json.dumps(result, indent=2))
    nv.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.local_entrypoint()
def main():
    print(run.remote(), flush=True)
