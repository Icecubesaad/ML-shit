"""Compute mask-area-normalised lesion-masking results with CIs and seeds from w5 data."""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[2]
d=pd.read_csv(ROOT/"reports/final_round/w5_xai_test.csv")
AREA={"A":0.455,"B":0.455,"Astar":0.374,"Cv2":0.374}  # frozen model-frame mask areas
out={}
for arm,g in d.groupby("arm"):
    v=g["lesion_mask_confidence_drop"].to_numpy(float)/AREA[arm]
    n=len(v); se=v.std(ddof=1)/np.sqrt(n)
    out[arm]={"n":int(n),"mean":float(v.mean()),"ci_low":float(v.mean()-1.96*se),
              "ci_high":float(v.mean()+1.96*se),"area":AREA[arm],"seeds":"42;123;2026"}
(ROOT/"reports/final_round/lesion_mask_norm.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
