"""Evidence for the paper audit: Cv2 on 704 DERMAHAIR pairs + Grad-CAM border diagnosis.

Both are read-only analyses; no model is retrained and no test choice is changed.
"""

import modal

app = modal.App("dm-ahr-real-hair-validation")
v = modal.Volume.from_name("dmahr-vit-vol")
nv = modal.Volume.from_name("dm-ahr-real-hair-validation")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1","torchvision==0.20.1","numpy==1.26.4","pandas==2.2.3",
                 "pillow==11.0.0","opencv-python-headless==4.10.0.84","scikit-image==0.24.0","tqdm==4.67.1")
    .env({"PYTHONPATH":"/root/proj/src","PYTHONUNBUFFERED":"1",
          "DATA_ROOT":"/vol/data","ARTIFACT_ROOT":"/vol/artifacts"})
    .add_local_dir("src","/root/proj/src")
    .add_local_dir("configs","/root/proj/configs")
    .add_local_dir("third_party","/root/proj/third_party")
)
OUT = "/new/reports/final_round"


@app.function(image=image, gpu="A100-80GB", timeout=86400, volumes={"/vol":v,"/new":nv})
def cv2_dermahair() -> dict:
    import json
    from pathlib import Path
    import numpy as np, pandas as pd
    from PIL import Image
    from dm_ahr_vit.config import load_config, sha256_file
    from dm_ahr_vit.diffusion import dmahr_adapter as ad
    ad._ensure_path()
    import core.metrics as Metrics
    v.reload(); nv.reload()
    cfg=load_config("configs/dmahr.json")
    ckpt=Path("/vol/artifacts/exports/diffusion/cv2_sampler_dmahr_v2_final_gen.pth")
    net=ad.load_model(cfg,ckpt,device="cuda")
    root=Path("/vol/data/raw/dermahair")
    pairs=[]
    for c in ("akiec","bcc","bkl","df","mel","nv","vasc"):
        for p in sorted((root/"Data_Skin_with_Hair"/c).glob("*.jpg")):
            q=root/"Data_Skin_without_Hair"/c/p.name
            if q.exists(): pairs.append((p,q))
    rows=[]
    for i in range(0,len(pairs),32):
        chunk=pairs[i:i+32]
        imgs=[Image.open(p).convert("RGB") for p,_ in chunk]
        outs,_=ad.clean_batch(net,imgs,cfg,device="cuda",seed=42,num_timesteps=50,
                              use_bf16=False,respaced=True,start_t=600)
        for (p,q),o in zip(chunk,outs):
            g=np.asarray(Image.open(q).convert("RGB").resize((128,128),Image.Resampling.BICUBIC))
            oo=np.asarray(o)
            if np.array_equal(oo,g): continue
            rows.append({"name":p.name,"psnr_up":float(Metrics.calculate_psnr(oo,g)),
                         "ssim_up":float(Metrics.calculate_ssim(oo,g))})
    df=pd.DataFrame(rows)
    out=Path(OUT); out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/"cv2_dermahair_704.csv",index=False)
    summary={"n":len(df),"psnr_up":float(df["psnr_up"].mean()),"ssim_up":float(df["ssim_up"].mean()),
             "checkpoint_sha256":sha256_file(ckpt),
             "sampler":"respaced DDIM, start_t=600, 50 steps, fp32, seed 42"}
    (out/"cv2_dermahair_704.json").write_text(json.dumps(summary,indent=2))
    nv.commit()
    return summary


@app.function(image=image, gpu="A100-80GB", timeout=86400, volumes={"/vol":v,"/new":nv})
def gradcam_border() -> dict:
    """Token-level norms, alternative target layer and edge-token ablation on 12 val images."""
    import json
    from pathlib import Path
    import numpy as np, torch, pandas as pd
    from dm_ahr_vit.config import load_config
    from dm_ahr_vit.data.dataset import ArmDataset, build_transforms
    from dm_ahr_vit.paths import isic_images_dir
    from dm_ahr_vit.vit.model import build_model, load_checkpoint
    from dm_ahr_vit.xai.batched import MultiLayerGradCAM
    v.reload(); nv.reload()
    cfg=load_config("configs/vit.json"); dev="cuda"
    splits=pd.read_csv("/vol/phase4/data/manifests/splits.csv")
    val=splits[splits["split"]=="val"].head(12)
    ids=set(val["image_id"])
    model=build_model(pretrained=True).to(dev)
    load_checkpoint(Path("/vol/phase4/artifacts/checkpoints/vit/A_seed42/best.pt"),model,map_location=dev)
    model.eval()
    ds=ArmDataset("A","val",splits,isic_images_dir(),Path("/vol/phase4/data/processed"),
                  build_transforms(cfg,train=False),image_ids=ids)
    res={"token_norm_edge_mean":[],"token_norm_center_mean":[],"ln1_edge_vs_center":[],
         "patch_edge_vs_center":[],"edge_ablation_confidence_drop":[]}
    with torch.no_grad():
        for i in range(min(12,len(ds))):
            x=ds[i]["image"][None].to(dev)
            # token norms from the last encoder block via forward hook
            acts={}
            def hook(m,inp,out): acts["tok"]=out.detach()
            h=model.encoder.layers[-1].ln_1.register_forward_hook(hook)
            logits=model(x); h.remove()
            t=acts["tok"]
            if t.dim()==3: t=t[:,1:,:]  # drop class token
            b,n,d=t.shape; g=int(round(n**0.5))
            norm=t.norm(dim=-1).reshape(b,g,g)[0].cpu().numpy()
            em=np.mean(np.concatenate([norm[0,:],norm[-1,:],norm[:,0],norm[:,-1]]))
            cm=np.mean(norm[1:-1,1:-1])
            res["token_norm_edge_mean"].append(float(em)); res["token_norm_center_mean"].append(float(cm))
            with MultiLayerGradCAM(model) as cam:
                grids,_=cam(x)
            for key,col in (("last_ln1","ln1_edge_vs_center"),("patch_grid","patch_edge_vs_center")):
                z=grids[key][0]
                a=z.cpu().numpy() if hasattr(z,"cpu") else np.asarray(z)
                e=np.mean(np.concatenate([a[0,:],a[-1,:],a[:,0],a[:,-1]]))
                c=np.mean(a[1:-1,1:-1]); res[col].append(float(e/(c+1e-9)))
            conf0=float(torch.softmax(logits.float(),1).max())
            xe=x.clone(); xe[:,:,:24,:]=0; xe[:,:,-24:,:]=0; xe[:,:,:,:24]=0; xe[:,:,:,-24:]=0
            with torch.no_grad(): conf1=float(torch.softmax(model(xe).float(),1).max())
            res["edge_ablation_confidence_drop"].append(conf0-conf1)
    out=Path(OUT); out.mkdir(parents=True,exist_ok=True)
    summary={k:{"mean":float(np.mean(v)),"min":float(np.min(v)),"max":float(np.max(v))}
             for k,v in res.items()}
    summary["n"]=len(res["token_norm_edge_mean"])
    (out/"gradcam_border_diagnosis.json").write_text(json.dumps(summary,indent=2))
    nv.commit()
    return summary


@app.local_entrypoint()
def main():
    print("cv2:", cv2_dermahair.remote(), flush=True)
    print("border:", gradcam_border.remote(), flush=True)
