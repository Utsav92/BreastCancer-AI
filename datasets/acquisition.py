"""Small, resumable public downloads. Never handles credentials or bypasses gates."""
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx
from datasets.registry import ROOT, sha256, write_manifest

def download(url, destination, max_bytes=50_000_000):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return sha256(destination)
    partial = destination.with_suffix(destination.suffix + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    with httpx.stream("GET", url, headers={"Range":f"bytes={start}-"} if start else {}, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        if start and r.status_code != 206:
            start = 0
        with partial.open("ab" if start else "wb") as f:
            size = start
            for block in r.iter_bytes():
                size += len(block)
                if size > max_bytes:
                    raise ValueError("Download exceeds configured per-file size budget")
                f.write(block)
    os.replace(partial, destination)
    return sha256(destination)

def acquire_busi(per_class=24, seed=42):
    if not 3 <= per_class <= 260:
        raise ValueError("Start with 3–260 images per class; larger acquisition requires an explicit new configuration")
    p = ROOT / "data/processed/busi"
    p.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        info = client.get("https://huggingface.co/api/datasets/MedOtter/BUSI").raise_for_status().json()
        rows = []
        for offset in range(0, 780, 100):
            response = client.get("https://datasets-server.huggingface.co/rows", params={"dataset":"MedOtter/BUSI","config":"default","split":"train","offset":offset,"length":100})
            response.raise_for_status()
            rows += [v["row"] for v in response.json()["rows"]]
    rng = random.Random(seed)
    selected = []
    for label in ["benign","malignant","normal"]:
        pool = [r for r in rows if r["class_label"] == label]
        selected += rng.sample(pool, min(per_class, len(pool)))
    def save(row):
        sample_id = row["image_id"].replace(" ", "_").replace("(", "").replace(")", "")
        ip, mp = p / "images" / f"{sample_id}.png", p / "masks" / f"{sample_id}.png"
        checksum = download(row["image"]["src"], ip)
        mask = row.get("mask")
        if mask:
            download(mask["src"], mp)
        return {"sample_id":sample_id,"path":ip.relative_to(ROOT).as_posix(),"mask":mp.relative_to(ROOT).as_posix() if mask else "", "mask_sha256":sha256(mp) if mask else None,"label":["benign","malignant","normal"].index(row["class_label"]),"class_name":row["class_label"],"patient_id":"","modality":"ultrasound","sha256":checksum,"source":"busi","approved_public":True}
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(save, selected))
    index = p / "index.json"
    index.write_text(json.dumps(records, indent=2))
    (p / "acquisition.json").write_text(json.dumps({"status":"public subset", "samples":len(records),"patients":None,"version":info.get("sha"),"checksum":sha256(index),"seed":seed,"per_class":per_class,"limitation":"Stratified convenience subset; patient identifiers unavailable; patient-level independence cannot be guaranteed"},indent=2))
    write_manifest()
    return index

