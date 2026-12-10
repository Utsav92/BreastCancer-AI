import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from datasets.registry import ROOT, sha256
from preprocessing.medical import read_image

def audit(records, near_distance=3):
    exact, hashes, resolutions = defaultdict(list), [], Counter()
    corrupt, invalid, missing = [], [], Counter()
    for i,r in enumerate(records):
        for key in ["patient_id","scanner","institution","label_provenance"]:
            if not r.get(key): missing[key] += 1
        if not r.get("path"):
            missing["image"]+=1
            if not (r.get("clinical_numeric") or r.get("clinical_categorical")):
                corrupt.append({"sample":r.get("sample_id"),"error":"Both image and clinical data missing"})
            continue
        try:
            p = ROOT/r["path"]
            exact[sha256(p)].append(i)
            im = read_image(p)
            resolutions[str(im.size)] += 1
            a = np.array(im.resize((9,8)),dtype=float)
            hashes.append((i,(a[:,1:]>a[:,:-1]).ravel()))
            if r.get("mask"):
                mask = read_image(ROOT/r["mask"])
                if mask.size != im.size: invalid.append({"sample":r["sample_id"],"error":"mask size mismatch"})
            for box in r.get("boxes",[]):
                x1,y1,x2,y2 = box
                if not (0<=x1<x2<=im.width and 0<=y1<y2<=im.height):
                    invalid.append({"sample":r["sample_id"],"error":"out-of-bounds or inverted box"})
        except Exception as e:
            corrupt.append({"sample":r.get("sample_id"),"error":str(e)})
    duplicates = [v for v in exact.values() if len(v)>1]
    near = [[i,j] for k,(i,a) in enumerate(hashes) for j,b in hashes[k+1:] if int(np.sum(a!=b))<=near_distance]
    # Connected components of exact and candidate near duplicates stay in one split.
    parent = list(range(len(records)))
    def root(i):
        while parent[i]!=i:
            i=parent[i]
        return i
    for component in duplicates+near:
        for i in component[1:]: parent[root(i)]=root(component[0])
    for i,r in enumerate(records): r["duplicate_cluster"] = str(root(i))
    patient_known = sum(bool(r.get("patient_id")) for r in records)
    return {"samples":len(records),"class_distribution":dict(Counter(str(r["label"]) for r in records)),"missing":dict(missing),"patient_ids_known":patient_known,"patients":len({r["patient_id"] for r in records if r.get("patient_id")}),"patient_independence": "grouped validation possible" if patient_known==len(records) else "cannot be guaranteed", "duplicates":duplicates,"near_duplicate_candidates":near,"near_duplicate_method":"64-bit difference hash Hamming distance; conservative grouping, visual review required", "corrupted_files":corrupt,"invalid_annotations":invalid,"resolution":dict(resolutions),"label_quality":"Source labels retained; not independently adjudicated", "scanner_distribution":dict(Counter(r.get("scanner","unavailable") for r in records)),"institution_distribution":dict(Counter(r.get("institution","unavailable") for r in records))}

def audit_index(path):
    path = Path(path)
    records=json.loads(path.read_text())
    report=audit(records)
    path.write_text(json.dumps(records,indent=2))
    (path.parent/"quality.json").write_text(json.dumps(report,indent=2))
    metadata=path.parent/"acquisition.json"
    if metadata.exists():
        acquisition=json.loads(metadata.read_text());acquisition["checksum"]=sha256(path)
        metadata.write_text(json.dumps(acquisition,indent=2))
        from datasets.registry import write_manifest
        write_manifest()
    return report

