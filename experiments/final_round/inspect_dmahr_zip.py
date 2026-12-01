import io
import zipfile
from pathlib import Path
from PIL import Image

z = zipfile.ZipFile("third_party/dmahr/dataset/akiec_16_128.zip")
out = Path("artifacts/diagnosis")
out.mkdir(parents=True, exist_ok=True)
for n in ("akiecskin_0.jpg", "akiecskin_1.jpg"):
    for kind in ("lr_16", "hr_128"):
        im = Image.open(io.BytesIO(z.read(f"akiec_16_128/{kind}/{n}"))).convert("RGB")
        im.resize((256, 256)).save(out / f"dmahr_zip_{kind}_{n}")
print("saved")
