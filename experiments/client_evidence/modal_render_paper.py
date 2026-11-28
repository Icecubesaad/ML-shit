"""Render the full IEEE-style paper DOCX to PDF with LibreOffice on Modal."""

import modal

app = modal.App("dm-ahr-real-hair-validation")
nv = modal.Volume.from_name("dm-ahr-real-hair-validation")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libreoffice-writer", "fonts-liberation", "libgl1", "libglib2.0-0")
    .pip_install("pymupdf==1.24.14")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_file("artifacts/reports/Full_Research_Paper.docx", "/tmp/Full_Research_Paper.docx")
)


@app.function(image=image, cpu=4, memory=16384, timeout=7200, volumes={"/new": nv})
def render() -> dict:
    import os
    import subprocess

    r = subprocess.run(
        ["soffice", "--headless", "--norestore",
         "-env:UserInstallation=file:///tmp/lo-profile",
         "--convert-to", "pdf", "--outdir", "/new",
         "/tmp/Full_Research_Paper.docx"],
        capture_output=True, text=True, timeout=3600)
    print(r.returncode, (r.stdout or "")[-400:], (r.stderr or "")[-400:], flush=True)
    if r.returncode != 0:
        raise RuntimeError("soffice failed")
    nv.commit()
    import pymupdf
    pdf = "/new/Full_Research_Paper.pdf"
    d = pymupdf.open(pdf)
    out = {"bytes": os.path.getsize(pdf), "pages": d.page_count}
    d.close()
    return out


@app.local_entrypoint()
def main():
    print(render.remote(), flush=True)
