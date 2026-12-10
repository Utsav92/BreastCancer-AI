import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

def split_records(records, seed=42):
    """Group known patients and duplicate clusters together; preserve official test sets."""
    n = len(records)
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i,r in enumerate(records):
        keys = [(k,r.get(k)) for k in ["patient_id","sha256","duplicate_cluster"] if r.get(k) not in (None,"")]
        for key in keys:
            if key in seen:
                parent[root(i)] = root(seen[key])
            seen[key] = i
    groups = np.array([root(i) for i in range(n)])
    labels = np.array([r["label"] for r in records])
    official = {r.get("split") for r in records} - {None,""}
    if official:
        if not all(r.get("split") in {"train","val","test"} for r in records):
            raise ValueError("Official partitions must cover all rows with train/val/test labels")
        split = {k:np.array([i for i,r in enumerate(records) if r["split"] == k]) for k in ["train","val","test"]}
        if len(split["val"]) == 0:
            candidates = split["train"]
            tr, va = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(candidates, labels[candidates], groups[candidates]))
            split.update(train=candidates[tr],val=candidates[va])
    else:
        if len(set(groups)) < 7:
            raise ValueError("Need at least seven independent groups for development partitions")
        trval, test = next(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(np.zeros(n),labels,groups))
        tr, val = next(StratifiedGroupKFold(6, shuffle=True, random_state=seed+1).split(trval,labels[trval],groups[trval]))
        split = {"train":trval[tr],"val":trval[val],"test":test}
    for a,b in [("train","val"),("train","test"),("val","test")]:
        if set(groups[split[a]]) & set(groups[split[b]]):
            raise ValueError(f"Patient or duplicate leakage between {a} and {b}")
    if any(len(v) == 0 for v in split.values()):
        raise ValueError("All three partitions must contain independent records")
    return split

