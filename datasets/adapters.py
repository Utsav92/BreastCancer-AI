"""Canonical local index import for collections acquired through their official portals."""
import json
import re
from pathlib import Path
from datasets.registry import ROOT, SOURCES, sha256, write_manifest

def parse_breakhis(path):
    m = re.fullmatch(r"SOB_([BM])_([A-Z]+)-(\d+)-([\w]+)-(40|100|200|400)-(\d+)\.png", Path(path).name)
    if not m:
        raise ValueError(f"Invalid BreaKHis filename: {path}")
    binary, subtype, year, patient, magnification, sequence = m.groups()
    return {"label":int(binary == "M"),"subtype":subtype,"patient_id":f"{year}-{patient}","magnification":int(magnification)}

def import_index(dataset, path):
    if dataset not in {s["id"] for s in SOURCES} - {"wisconsin","busi"}:
        raise ValueError("Unsupported manually imported dataset")
    records = json.loads(Path(path).read_text())
    if not records:
        raise ValueError("No records supplied")
    ids = set()
    for r in records:
        if not r.get("patient_id"):
            raise ValueError("A reliable source patient ID is required for this collection")
        if dataset=="cbis_ddsm":
            # TCIA warns that modality/view-specific DICOM IDs are aliases of participants.
            match=re.search(r"P_(\d+)",str(r["patient_id"]))
            if match:r["patient_id"]="P_"+match.group(1)
        for key in ["sample_id","path","label","task","label_provenance"]:
            if key not in r:
                raise ValueError(f"Missing {key}")
        if not isinstance(r["label"],int) or isinstance(r["label"],bool) or r["label"]<0:
            raise ValueError("Task class labels must be nonnegative integers grounded in source metadata")
        if r["sample_id"] in ids:
            raise ValueError("Duplicate sample ID")
        ids.add(r["sample_id"])
        f = (ROOT / r["path"]).resolve() if r["path"] else None
        if f is None:
            if not (r.get("clinical_numeric") or r.get("clinical_categorical")) or r.get("clinical_patient_id")!=r["patient_id"]:
                raise ValueError("A missing image requires genuine source clinical data for this patient")
            r["approved_public"]=False
        else:
            if not f.is_relative_to(ROOT / "data") or not f.is_file():
                raise ValueError("Indexed files must exist within project data/")
            r["path"]=f.relative_to(ROOT).as_posix()
        for key in ["mask"]:
            if r.get(key):
                annotation=(ROOT/r[key]).resolve()
                if not annotation.is_relative_to(ROOT/"data") or not annotation.is_file():raise ValueError("Reference annotations must exist within project data/")
                r[key]=annotation.relative_to(ROOT).as_posix()
                r["mask_sha256"]=sha256(annotation)
        for view,value in r.get("views",{}).items():
            if value:
                image=(ROOT/value).resolve()
                if not image.is_relative_to(ROOT/"data") or not image.is_file():raise ValueError("View files must exist within project data/")
                r["views"][view]=image.relative_to(ROOT).as_posix()
        if dataset == "vindr_mammo" and r["task"] == "pathology_classification" and not r.get("pathology_confirmed"):
            raise ValueError("BI-RADS cannot be relabeled as cancer pathology")
        if dataset == "duke_mri" and r["task"] == "benign_malignant_screening":
            raise ValueError("Duke cancer-only cohort is not a screening benchmark")
        if dataset == "ispy2":
            if "prediction_time" not in r or "feature_times" not in r:
                raise ValueError("I-SPY2 requires prediction_time and per-feature availability times")
            from datetime import datetime
            import math
            def timestamp(value):
                if isinstance(value,(float,int)):
                    if not math.isfinite(value):raise ValueError("Availability times must be finite")
                    return float(value)
                parsed=datetime.fromisoformat(value.replace("Z","+00:00"))
                if parsed.tzinfo is None:raise ValueError("Use timezone-aware availability timestamps")
                return parsed.timestamp()
            features={**r.get("clinical",{}),**r.get("clinical_numeric",{}),**r.get("clinical_categorical",{})}
            if not set(features).issubset(r["feature_times"]):raise ValueError("Every clinical input needs a documented availability time")
            numeric_time=isinstance(r["prediction_time"],(float,int))
            if any(isinstance(t,(float,int))!=numeric_time for t in r["feature_times"].values()):raise ValueError("Use consistent timestamp types and units")
            if any(timestamp(v) > timestamp(r["prediction_time"]) for v in r["feature_times"].values()):
                raise ValueError("Post-prediction variable would leak outcome information")
            if any(any(term in k.lower() for term in ["pcr","outcome","residual_cancer_burden","post_treatment"]) for k in features):
                raise ValueError("Outcome variables cannot be model inputs")
        r.update(source=dataset, sha256=sha256(f) if f else None, approved_public=bool(r.get("approved_public",False)))
    p = ROOT / "data/processed" / dataset
    p.mkdir(parents=True, exist_ok=True)
    out = p / "index.json"
    out.write_text(json.dumps(records, indent=2))
    (p / "acquisition.json").write_text(json.dumps({"status":"local import — terms user-verified", "samples":len(records),"images":sum(bool(r["path"]) for r in records),"patients":len({r["patient_id"] for r in records}),"version":"user imported; see label_provenance per record","checksum":sha256(out)}, indent=2))
    write_manifest()
    return out

