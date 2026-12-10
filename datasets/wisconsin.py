import json
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from datasets.registry import ROOT, sha256, write_manifest

def load(seed=42):
    data = load_breast_cancer()
    # sklearn uses malignant=0. All platform binary experiments use malignant=1.
    x, y = data.data.astype(np.float32), (data.target == 0).astype(np.int64)
    train, hold = train_test_split(np.arange(len(y)), test_size=.30, stratify=y, random_state=seed)
    val, test = train_test_split(hold, test_size=.5, stratify=y[hold], random_state=seed)
    return x, y, {"train":train, "val":val, "test":test}, list(data.feature_names)

def acquire():
    x, y, splits, names = load()
    p = ROOT / "data/processed/wisconsin"
    p.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p / "data.npz", x=x, y=y, **splits, feature_names=names)
    (p / "acquisition.json").write_text(json.dumps({"status":"available", "samples":len(y), "patients":None, "version":"sklearn bundled WDBC", "checksum":sha256(p / "data.npz"), "limitation":"No patient IDs in sklearn loader; stratified sample-level split, not verified patient independence"}, indent=2))
    write_manifest()
    return p

