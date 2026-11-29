"""Point 3: retuned DullRazor on the 704 DERMAHAIR pairs (CPU, cheap).

Uses the retuned detector + frozen DullRazor config, the exact same procedure as
reports/client_evidence but on all usable pairs. Reports beside the released checkpoint.
"""

import modal

app = modal.App("dm-ahr-real-hair-validation")
v = modal.Volume.from_name("dmahr-vit-vol")
nv = modal.Volume.from_name("dm-ahr-real-hair-validation")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1","torchvision==0.20.1","numpy==1.26.4","pandas==2.2.3",
                 "pillow==11.0.0","opencv-python-headless==4.10.0.84","scikit-image==0.24.0")
    .env({"PYTHONPATH":"/root/proj/src","PYTHONUNBUFFERED":"1",
          "DATA_ROOT":"/vol/data","ARTIFACT_ROOT":"/vol/artifacts"})
    .add_local_dir("src","/root/proj/src")
    .add_local_dir("configs","/root/proj/configs")
    .add_local_dir("third_party","/root/proj/third_party")
)


@app.function(image=image, cpu=8, memory=32768, timeout=3600, volumes={"/vol":v,"/new":nv})
def run() -> dict:
    import json
    from pathlib import Path
    import cv2, numpy as np, pandas as pd
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    v.reload(); nv.reload()
    from dm_ahr_vit.hair.dullrazor import apply_dullrazor
    from dm_ahr_vit.config import load_config, sha256_file
    from dm_ahr_vit.diffusion import dmahr_adapter as ad
    ad._ensure_path()
    import core.metrics as Metrics

    dc = load_config("configs/dullrazor.json")
    retuned = json.loads(Path("/new/reports/real_hair_validation/detector_retune.json").read_text())["config"]

    def kernel(length, angle):
        k=np.zeros((length,length),np.uint8); c=length//2; r=np.deg2rad(angle)
        dx,dy=int(round(c*np.cos(r))),int(round(c*np.sin(r)))
        cv2.line(k,(c-dx,c-dy),(c+dx,c+dy),1,1); return k
    def detect(arr):
        gray=cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY)
        dark=np.zeros_like(gray); light=np.zeros_like(gray)
        for i in range(12):
            k=kernel(retuned["kernel_length"],180.0*i/12)
            dark=np.maximum(dark,cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,k))
            if retuned.get("light_hair",True):
                light=np.maximum(light,cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,k))
        mask=(dark>retuned["blackhat_threshold"]).astype(np.uint8)
        if retuned.get("light_hair",True):
            mask|=(light>retuned["tophat_threshold"]).astype(np.uint8)
        n,lab,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
        keep=np.zeros_like(mask)
        for i in range(1,n):
            if int(stats[i,cv2.CC_STAT_AREA])>=retuned["min_component_area"]:
                keep[lab==i]=1
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(retuned["dilate_kernel"],retuned["dilate_kernel"]))
        return cv2.dilate(keep,k,iterations=retuned["dilate_iterations"])

    root=Path("/vol/data/raw/dermahair")
    pairs=[]
    for c in ("akiec","bcc","bkl","df","mel","nv","vasc"):
        for p in sorted((root/"Data_Skin_with_Hair"/c).glob("*.jpg")):
            q=root/"Data_Skin_without_Hair"/c/p.name
            if q.exists(): pairs.append((p,q))
    rows=[]
    for p,q in pairs:
        hairy=np.asarray(Image.open(p).convert("RGB").resize((128,128),Image.Resampling.BICUBIC))
        clean=np.asarray(Image.open(q).convert("RGB").resize((128,128),Image.Resampling.BICUBIC))
        # Exclude pixel-identical pairs, as in the 704-pair released-checkpoint reproduction.
        if np.array_equal(hairy, clean):
            continue
        m=detect(hairy)
        out=apply_dullrazor(hairy,m,dc)
        rows.append({"psnr_up":float(Metrics.calculate_psnr(out,clean)),
                     "ssim_up":float(Metrics.calculate_ssim(out,clean)),
                     "psnr_sk":float(peak_signal_noise_ratio(clean,out,data_range=255)),
                     "ssim_sk":float(structural_similarity(clean,out,data_range=255,channel_axis=2,win_size=7))})
    df=pd.DataFrame(rows)
    # exclude pixel-identical pairs as in the 704-pair reproduction
    valid=df[df["psnr_up"]<255].copy()
    out=Path("/new/reports/final_round")
    out.mkdir(parents=True,exist_ok=True)
    valid.to_csv(out/"dermahair_retuned_dullrazor_704.csv",index=False)
    summary={"n_pairs":len(pairs),"n_valid":len(valid),
             "retuned_detector_sha256":sha256_file("/new/reports/real_hair_validation/detector_retune.json"),
             "dullrazor_config_sha256":sha256_file("/root/proj/configs/dullrazor.json"),
             "psnr_up":float(valid["psnr_up"].mean()),"ssim_up":float(valid["ssim_up"].mean()),
             "psnr_sk":float(valid["psnr_sk"].mean()),"ssim_sk":float(valid["ssim_sk"].mean())}
    (out/"dermahair_retuned_dullrazor_704.json").write_text(json.dumps(summary,indent=2))
    nv.commit()
    return summary


@app.local_entrypoint()
def main():
    print(run.remote(),flush=True)
