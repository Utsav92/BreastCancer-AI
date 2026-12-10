from __future__ import annotations
import json
import subprocess
import sys
import threading
import uuid
from typing import Literal
from pathlib import Path
import numpy as np
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel,Field,ConfigDict,field_validator
from datasets.registry import ROOT,DISCLAIMER,registry
from datasets.wisconsin import load
from inference.service import experiments,model_records,model_record,sample_records,sample_record,predict_tabular,predict_image,load_model,image_tensor,image_uri,provenance
from training.device import memory,get_device
import torch
torch.set_num_threads(min(4,__import__("os").cpu_count() or 1))

app=FastAPI(title="BreastCancer AI",version="0.1.0",description=DISCLAIMER)
app.add_middleware(CORSMiddleware,allow_origins=["http://127.0.0.1:5178","http://localhost:5178"],allow_methods=["GET","POST"],allow_headers=["Content-Type"])

@app.middleware("http")
async def local_only(request:Request,call_next):
    host=request.headers.get("host","").split(":")[0]
    if host not in {"localhost","127.0.0.1","testserver"}:
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail":"Local research service accepts loopback hosts only"},status_code=403)
    if int(request.headers.get("content-length","0"))>65536:
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail":"Request too large; public indexed samples only"},status_code=413)
    response=await call_next(request)
    response.headers["Cache-Control"]="no-store"
    response.headers["X-Content-Type-Options"]="nosniff"
    return response

def guarded(fn,*args):
    try:return fn(*args)
    except (ValueError,FileNotFoundError,KeyError) as e:raise HTTPException(409,str(e)) from e

class StrictModel(BaseModel):
    model_config=ConfigDict(extra="forbid")

class TabularRequest(StrictModel):
    model_id:str=Field(max_length=200)
    values:list[float]=Field(min_length=30,max_length=30)
    @field_validator("values")
    @classmethod
    def finite(cls,v):
        if not np.isfinite(v).all():raise ValueError("All measurements must be finite")
        return v

class SampleRequest(StrictModel):
    model_id:str=Field(max_length=200)
    sample_id:str=Field(max_length=100)

class ExplainRequest(SampleRequest):
    method:Literal["gradcam","gradcam++","integrated_gradients","occlusion","shap","permutation"]="gradcam"
    tabular_index:int|None=Field(default=None,ge=0,lt=569)

class EvaluateRequest(StrictModel):
    model_id:str=Field(max_length=200)

@app.get("/api/health")
def health():return {"status":"ok","device":str(get_device()),"memory":memory(),"research_use":DISCLAIMER,"data_retention":False}

@app.get("/api/datasets")
def datasets():return registry()

@app.get("/api/models")
def models():return model_records()

@app.get("/api/experiments")
def experiment_list():return experiments()

@app.get("/api/metrics")
def metrics():return [{"model_id":m["id"],"name":m["name"],"dataset":m["dataset"],"metrics":m["metrics"]} for m in model_records()]

@app.get("/api/research-samples")
def samples(dataset:str|None=None):
    return [{k:v for k,v in r.items() if k not in {"path","mask","patient_id","clinical","clinical_numeric","clinical_categorical"}}|{"image_url":f"/api/research-samples/{r['sample_id']}/image","mask_url":f"/api/research-samples/{r['sample_id']}/mask" if r.get("mask") else None} for r in sample_records() if dataset is None or r["source"]==dataset]

@app.get("/api/research-samples/{sample_id}/{kind}")
def sample_asset(sample_id:str,kind:Literal["image","mask"]):
    r=guarded(sample_record,sample_id);path=r.get("path" if kind=="image" else "mask")
    if not path:raise HTTPException(404,"No source annotation available")
    # Decode to PNG in memory: never expose arbitrary files or DICOM headers.
    from preprocessing.medical import read_image
    import io
    from fastapi.responses import Response
    image=read_image(ROOT/path);b=io.BytesIO();image.save(b,format="PNG")
    return Response(b.getvalue(),media_type="image/png")

@app.get("/api/tabular-samples")
def tabular_samples():
    x,y,s,names=load()
    # Demonstration uses held-out rows; they are disclosed as source-labeled research samples.
    return {"feature_names":names,"samples":[{"id":int(i),"values":x[i].tolist(),"label":int(y[i])} for i in s["test"][:12]],"provenance":"sklearn WDBC; FNA image measurements"}

@app.get("/api/volume-fixture")
def volume_fixture():
    x,y,z=np.mgrid[-1:1:64j,-1:1:64j,-1:1:64j]
    phantom=95*np.exp(-3*(x*x/.7+y*y/.5+z*z/.9))+140*np.exp(-60*((x-.2)**2+(y-.1)**2+(z+.15)**2))
    values=np.clip(phantom,0,255).astype(np.uint8)
    return {"shape":[64,64,64],"spacing":[1.,1.,1.],"data":values.ravel(order="F").tolist(),"provenance":"SYNTHETIC software geometry fixture, analytically generated; not a medical scan."}

@app.get("/api/research-volumes")
def research_volumes():
    return [{"sample_id":r["sample_id"],"source":r["source"]} for r in sample_records() if r.get("modality","").lower()=="mri" and r["path"].endswith((".nii",".nii.gz",".npy"))]

@app.get("/api/research-volumes/{sample_id}")
def research_volume(sample_id:str):
    r=guarded(sample_record,sample_id)
    if r.get("modality","").lower()!="mri":raise HTTPException(422,"Not a source MRI volume")
    path=ROOT/r["path"]
    from preprocessing.medical import load_nifti,normalize
    if path.suffix==".npy":
        volume=normalize(np.load(path,mmap_mode="r"));spacing=r.get("spacing")
        if not spacing:raise HTTPException(409,"Array volume needs source voxel spacing and documented canonical RAS orientation")
    else:
        volume,metadata=guarded(load_nifti,path);spacing=metadata["spacing"]
    stride=np.maximum(np.ceil(np.array(volume.shape)/96).astype(int),1)
    reduced=volume[::stride[0],::stride[1],::stride[2]]
    return {"shape":list(reduced.shape),"spacing":(np.array(spacing)*stride).tolist(),"data":(reduced*255).astype(np.uint8).ravel(order="F").tolist(),"provenance":f"Approved public MRI research sample {sample_id}; {r['source']}; canonical RAS; display-only strided reduction. No tumour segmentation inferred."}

@app.post("/api/predict/tabular")
def tabular(req:TabularRequest):return guarded(predict_tabular,req.model_id,req.values)

def image_request(req,modality):
    row=guarded(sample_record,req.sample_id)
    if row["modality"]!=modality:raise HTTPException(422,"Sample modality is incompatible with this endpoint")
    return guarded(predict_image,req.model_id,req.sample_id,"classification")

@app.post("/api/predict/mammography")
def mammography(req:SampleRequest):return image_request(req,"mammography")
@app.post("/api/predict/ultrasound")
def ultrasound(req:SampleRequest):return image_request(req,"ultrasound")
@app.post("/api/predict/histopathology")
def histopathology(req:SampleRequest):return image_request(req,"histopathology")
@app.post("/api/segment")
def segment(req:SampleRequest):return guarded(predict_image,req.model_id,req.sample_id,"segmentation")
@app.post("/api/detect")
def detect(req:SampleRequest):return guarded(predict_image,req.model_id,req.sample_id,"detection")

@app.post("/api/evaluate")
def evaluate(req:EvaluateRequest):
    record=guarded(model_record,req.model_id)
    return {**provenance(record),"metrics":record["metrics"],"ci":record.get("ci"),"evaluation":"Saved held-out evaluation; no test-set tuning exposed by the API"}

@app.post("/api/explain")
def explain(req:ExplainRequest):
    record=guarded(model_record,req.model_id)
    if record["family"]=="classical":
        if req.method=="permutation":return {**provenance(record),"method":"validation permutation importance","features":record["features"]}
        if req.method!="shap" or req.tabular_index is None:raise HTTPException(422,"Choose SHAP with tabular_index or permutation importance")
        try:import shap
        except ImportError:raise HTTPException(409,"Install optional SHAP dependency")
        x,y,s,names=load();bundle=load_model(req.model_id)
        explainer=shap.Explainer(bundle["pipeline"].predict_proba,x[s["train"][:32]],algorithm="permutation",seed=42)
        values=explainer(x[req.tabular_index:req.tabular_index+1],max_evals=61)
        return {**provenance(record),"method":"SHAP permutation; raw pipeline class-1 output","features":[{"name":n,"value":float(v)} for n,v in zip(names,values.values[0,:,1])],"base_value":float(values.base_values[0,1]),"limitation":"One permutation pass; attribution has Monte Carlo uncertainty"}
    if record["family"]!="cnn":raise HTTPException(409,"Activation explanations currently support trained BreastNet-CNN classifiers")
    row=guarded(sample_record,req.sample_id)
    if row["source"]!=record["dataset"]:raise HTTPException(422,"Incompatible dataset")
    from explainability.attribution import grad_cam,integrated_gradients,occlusion
    model=load_model(req.model_id);x=image_tensor(row,record)
    import torch
    with torch.no_grad():target=int(model(x).argmax(1)[0])
    if req.method in {"gradcam","gradcam++"}:heat=grad_cam(model,model.encoder.stages[-1],x,target,req.method=="gradcam++")[0,0]
    elif req.method=="integrated_gradients":heat=abs(integrated_gradients(model,x,target)[0]).mean(0)
    elif req.method=="occlusion":heat=occlusion(model,x,target)[0,0]
    else:raise HTTPException(422,"Method incompatible with CNN")
    heat=(heat-heat.min())/(heat.max()-heat.min()+1e-8)
    original=x[0,0].numpy();rgb=np.stack([original]*3,-1)
    colors=np.stack([heat,.3*heat,1-heat],-1)
    return {**provenance(record),"heatmap":image_uri(heat),"overlay":image_uri(.65*rgb+.35*colors),"method":req.method,"target_class":target,"limitation":"Activation and feature attribution are not proof of cancer or radiologist-like reasoning"}

class TrainRequest(StrictModel):
    dataset:Literal["wisconsin","busi"]="wisconsin"
    architecture:Literal["classical","mlp","cnn","unet","vit"]="classical"
    epochs:int=Field(default=3,ge=1,le=50)

job_lock=threading.Lock();jobs={}

@app.get("/api/jobs")
def job_list():
    result=[]
    for job in jobs.values():
        log=ROOT/"experiments"/f"job-{job['id']}.log"
        history=[]
        if log.exists():
            for line in log.read_text(errors="replace").splitlines():
                try:
                    row=json.loads(line)
                    if "epoch" in row and "val_loss" in row:history.append(row)
                except (ValueError,TypeError):continue
        result.append({**job,"history":history})
    return result

@app.post("/api/train",status_code=202)
def launch(req:TrainRequest):
    if (req.dataset=="wisconsin")!=(req.architecture in {"classical","mlp"}):raise HTTPException(422,"Incompatible dataset and architecture")
    if req.dataset=="busi" and not (ROOT/"data/processed/busi/index.json").exists():raise HTTPException(409,"Acquire the BUSI public subset first")
    if not job_lock.acquire(blocking=False):raise HTTPException(409,"A training job is already running")
    job_id=uuid.uuid4().hex[:12];log=ROOT/"experiments"/f"job-{job_id}.log"
    jobs[job_id]={"id":job_id,"status":"running","dataset":req.dataset,"architecture":req.architecture}
    def worker():
        try:
            with log.open("w") as f:
                result=subprocess.run([sys.executable,"-m","scripts.train","--dataset",req.dataset,"--architecture",req.architecture,"--config","configs/smoke.yaml","--epochs",str(req.epochs)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=7200)
            jobs[job_id].update(status="completed" if result.returncode==0 else "failed",exit_code=result.returncode,log_tail=log.read_text()[-4000:])
        except Exception as e:jobs[job_id].update(status="failed",error=str(e))
        finally:job_lock.release()
    threading.Thread(target=worker,daemon=True).start()
    return jobs[job_id]

dist=ROOT/"frontend/dist"
if dist.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/assets",StaticFiles(directory=dist/"assets"),name="assets")
    @app.get("/")
    def frontend():return FileResponse(dist/"index.html")
    @app.get("/favicon.svg")
    def favicon():return FileResponse(dist/"favicon.svg",media_type="image/svg+xml")

