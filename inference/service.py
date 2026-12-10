import base64
import io
import json
from functools import lru_cache
import joblib
import numpy as np
import torch
from PIL import Image
from scipy.special import expit
from datasets.registry import ROOT,DISCLAIMER
from datasets.wisconsin import load
from preprocessing.medical import read_image,letterbox
from training.experiments import make_model

def experiments():
    rows=[]
    for f in (ROOT/"experiments").glob("*/result.json"):
        try:rows.append(json.loads(f.read_text()))
        except (ValueError,OSError):continue
    return sorted(rows,key=lambda r:r.get("created_at",""),reverse=True)

def model_records():
    return [m for e in experiments() for m in e.get("models",[])]

def model_record(model_id):
    for m in model_records():
        if m["id"]==model_id:return m
    raise ValueError("Model not found; train and evaluate the requested configuration first")

def sample_records():
    rows=[]
    for index in (ROOT/"data/processed").glob("*/index.json"):
        rows += [r for r in json.loads(index.read_text()) if r.get("approved_public")]
    return rows

def sample_record(sample_id):
    for r in sample_records():
        if r["sample_id"]==sample_id:return r
    raise ValueError("Sample not found in the approved public research index")

@lru_cache(maxsize=3)
def load_model(model_id):
    record=model_record(model_id)
    path=(ROOT/record["path"]).resolve()
    if not path.is_relative_to(ROOT/"experiments") or not path.exists():raise ValueError("Unavailable registered artifact")
    if record["family"]=="classical":return joblib.load(path)
    if record["family"]=="mlp":
        from models.tabular_mlp import TabularMLP
        model=TabularMLP()
    else:model=make_model(record["family"],record["classes"],record["size"],record["channels"])
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(checkpoint["model"]);return model.eval()

def provenance(record):
    return {"model_id":record["id"],"model_version":record["version"],"dataset":record["dataset"],"run_id":record["run_id"],"limitations":record["limitations"],"research_use":DISCLAIMER,"retained_input":False}

def predict_tabular(model_id,values):
    record=model_record(model_id)
    if record["dataset"]!="wisconsin":raise ValueError("Tabular inputs require a Wisconsin model")
    x=np.asarray(values,dtype="float32").reshape(1,-1)
    if x.shape[1]!=30 or not np.isfinite(x).all():raise ValueError("Exactly 30 finite FNA-derived measurements required")
    model=load_model(model_id)
    if record["family"]=="classical":
        raw=float(model["pipeline"].predict_proba(x)[0,1])
        logit=np.log(np.clip(raw,1e-6,1-1e-6)/np.clip(1-raw,1e-6,1))
        prob=float(model["calibrator"].predict_proba([[logit]])[0,1])
    else:
        scaler=joblib.load(ROOT/"experiments"/record["run_id"]/"scaler.joblib")
        with torch.no_grad():logit=float(model(torch.tensor(scaler.transform(x).astype("float32")))[0,0])
        raw=float(expit(logit));prob=float(expit(logit/record.get("temperature",1)))
    return {**provenance(record),"raw_score":raw,"calibrated_score":prob,"positive_class":"malignant source label","threshold":record["threshold"],"predicted_class":int(prob>=record["threshold"]),"uncertainty":{"entropy":float(-prob*np.log(prob+1e-8)-(1-prob)*np.log(1-prob+1e-8)),"abstain":max(prob,1-prob)<.65,"policy":"Exploratory fixed confidence threshold; not validated for clinical decisions"},"interpretation":"Dataset-label model output; not an individual's cancer risk"}

def image_tensor(row,record):
    im=letterbox(read_image(ROOT/row["path"],record["channels"]),record["size"])
    a=np.array(im,dtype=np.float32)/255
    return torch.tensor(a[None,None] if a.ndim==2 else a.transpose(2,0,1)[None])

def image_uri(array):
    a=np.asarray(array)
    if a.dtype!=np.uint8:a=(np.clip(a,0,1)*255).astype("uint8")
    buffer=io.BytesIO();Image.fromarray(a).save(buffer,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode()

def predict_image(model_id,sample_id,task):
    record=model_record(model_id);row=sample_record(sample_id)
    if record["dataset"]!=row["source"] or record["task"]!=task:raise ValueError("Sample provenance or model task is incompatible")
    if record["family"] not in {"cnn","vit","pathology","unet","detector"}:raise ValueError("This model requires a structured paired/volumetric input adapter")
    x=image_tensor(row,record);model=load_model(model_id)
    with torch.no_grad():
        if task=="detection":
            p=model.predict(x)[0]
            output={k:v.tolist() for k,v in p.items()}
            from preprocessing.medical import transform_boxes
            source=read_image(ROOT/row["path"])
            output["ground_truth_boxes"]=(transform_boxes(row.get("boxes",[]),source.size,record["size"])/record["size"]).tolist()
            output["ground_truth_labels"]=row.get("box_labels",[])
            output["annotation_provenance"]=row.get("box_provenance","source index")
            output["coordinate_system"]="normalized letterboxed model input"
        else:
            logits=model(x)
            if task=="segmentation":
                mask=logits.sigmoid()[0,0].numpy()
                output={"predicted_mask":image_uri(mask>=.5),"probability_map":image_uri(mask),"threshold":.5,"dimensions":"pixels only; no physical tumour dimensions inferred"}
            else:
                raw=logits.softmax(-1)[0].numpy();p=(logits/record.get("temperature",1)).softmax(-1)[0].numpy()
                output={"raw_scores":raw.tolist(),"calibrated_scores":p.tolist(),"predicted_class":int(p.argmax()),"class_names":["benign","malignant","normal"] if row["source"]=="busi" else list(range(len(p))),"uncertainty":{"entropy":float(-(p*np.log(p+1e-8)).sum()),"abstain":float(p.max())<.65,"policy":"Exploratory fixed confidence threshold"}}
    return {**provenance(record),"sample_id":sample_id,"source_label":row["label"],"output":output}

