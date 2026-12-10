import json
import re
import time
import uuid
from datetime import datetime,timezone
import joblib
import numpy as np
import torch
from scipy.special import expit,softmax
from sklearn.model_selection import StratifiedKFold,RandomizedSearchCV
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader,TensorDataset
from datasets.registry import ROOT,DISCLAIMER
from datasets.wisconsin import load,acquire
from datasets.imaging import ImageDataset
from models.classical_ml import candidates,pipeline
from models.tabular_mlp import TabularMLP
from evaluation.metrics import classification_metrics,select_threshold,bootstrap_ci,segmentation_metrics
from evaluation.calibration import fit_temperature
from preprocessing.splits import split_records
from preprocessing.quality import audit_index
from training.device import seed_everything,get_device
from training.engine import train,collect

def new_run(prefix):
    run_id=f"{prefix}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    out=ROOT/"experiments"/run_id;out.mkdir(parents=True)
    return run_id,out

def save_result(out,data):
    data.update(research_use=DISCLAIMER,created_at=datetime.now(timezone.utc).isoformat())
    (out/"result.json").write_text(json.dumps(data,indent=2,allow_nan=False))

def classical(search_iterations=3,seed=42):
    seed_everything(seed);acquire()
    x,y,split,names=load(seed)
    run_id,out=new_run("wisconsin-classical")
    (out/"splits.json").write_text(json.dumps({k:v.tolist() for k,v in split.items()},indent=2))
    tr,va,te=[split[k] for k in ["train","val","test"]]
    available,skipped=candidates(seed);models=[]
    for name,(estimator,params) in available.items():
        started=time.perf_counter()
        search=RandomizedSearchCV(pipeline(estimator),params,n_iter=search_iterations,scoring="roc_auc",cv=StratifiedKFold(3,shuffle=True,random_state=seed),random_state=seed,n_jobs=1,error_score="raise")
        search.fit(x[tr],y[tr]);model=search.best_estimator_
        raw_val=model.predict_proba(x[va])[:,1]
        # Platt model fitted on validation only, never on held-out test.
        logit=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))[:,None]
        calibrator=LogisticRegression(C=1,random_state=seed).fit(logit(raw_val),y[va])
        vp=calibrator.predict_proba(logit(raw_val))[:,1]
        threshold=select_threshold(y[va],vp)
        started_infer=time.perf_counter();raw=model.predict_proba(x[te])[:,1]
        probs=calibrator.predict_proba(logit(raw))[:,1]
        latency=(time.perf_counter()-started_infer)/len(te)*1000
        slug=re.sub(r"[^a-z0-9]+","-",name.lower())
        artifact=out/f"{slug}.joblib"
        joblib.dump({"pipeline":model,"calibrator":calibrator,"threshold":threshold,"feature_names":names,"split_seed":seed},artifact)
        importance=permutation_importance(model,x[va],y[va],n_repeats=5,random_state=seed,scoring="roc_auc",n_jobs=1)
        m={"id":f"{run_id}__{slug}","run_id":run_id,"name":name,"family":"classical","dataset":"wisconsin","task":"classification","path":artifact.relative_to(ROOT).as_posix(),"version":"0.1.0","metrics":classification_metrics(y[te],probs,threshold),"raw_metrics":classification_metrics(y[te],raw),"val_metrics":classification_metrics(y[va],vp,threshold),"ci":bootstrap_ci(y[te],probs),"threshold":threshold,"calibration":"Platt scaling on validation partition","duration_seconds":time.perf_counter()-started,"latency_ms":latency,"checkpoint_bytes":artifact.stat().st_size,"cv_auc":float(search.best_score_),"best_params":search.best_params_,"features":[{"name":n,"importance":float(v),"std":float(s)} for n,v,s in zip(names,importance.importances_mean,importance.importances_std)],"limitations":["Small FNA-feature cohort; no clinical-record or imaging claim","Sample-level split; no patient IDs exposed by sklearn","Validation is used for calibration and threshold selection; test evaluated once"]}
        models.append(m)
        save_result(out,{"id":run_id,"dataset":"wisconsin","status":"running","split_sizes":{k:len(v) for k,v in split.items()},"seed":seed,"models":models,"skipped":skipped})
        print(f"{name}: held-out ROC-AUC {m['metrics'].get('roc_auc'):.4f}",flush=True)
    # Champion selection uses validation alone. Test performance never selects a model.
    champion=max(models,key=lambda v:v["val_metrics"]["balanced_accuracy"])
    save_result(out,{"id":run_id,"dataset":"wisconsin","status":"completed","split_sizes":{k:len(v) for k,v in split.items()},"seed":seed,"models":models,"champion":champion["id"],"selection_rule":"maximum validation balanced accuracy","skipped":skipped})
    corr=np.corrcoef(x[tr],rowvar=False)
    q1,q3=np.percentile(x[tr],[25,75],axis=0);iqr=q3-q1
    (out/"data-analysis.json").write_text(json.dumps({"feature_names":names,"train_correlation":corr.tolist(),"train_missing":int(np.isnan(x[tr]).sum()),"train_outliers_iqr":((x[tr]<q1-1.5*iqr)|(x[tr]>q3+1.5*iqr)).sum(0).tolist(),"positive_label":"malignant","patient_ids":"unavailable"},indent=2))
    return out

def tabular(config):
    seed=config.get("seed",42);seed_everything(seed);acquire()
    x,y,split,names=load(seed);scaler=StandardScaler().fit(x[split["train"]]);z=scaler.transform(x).astype("float32")
    loaders={k:DataLoader(TensorDataset(torch.tensor(z[idx]),torch.tensor(y[idx])),batch_size=config.get("batch_size",16),shuffle=k=="train",num_workers=0,drop_last=k=="train" and len(idx)%config.get("batch_size",16)==1) for k,idx in split.items()}
    run_id,out=new_run("wisconsin-mlp");model=TabularMLP()
    stats=train(model,loaders["train"],loaders["val"],out,config)
    vl,vy=collect(model,loaders["val"]);tl,ty=collect(model,loaders["test"])
    temp=fit_temperature(vl,vy);vp=expit(vl.flatten()/temp);p=expit(tl.flatten()/temp);threshold=select_threshold(vy,vp)
    joblib.dump(scaler,out/"scaler.joblib")
    record={"id":run_id+"__mlp","run_id":run_id,"name":"Tabular MLP","family":"mlp","dataset":"wisconsin","task":"classification","path":(out/"best.pt").relative_to(ROOT).as_posix(),"version":"0.1.0","metrics":classification_metrics(ty,p,threshold),"raw_metrics":classification_metrics(ty,expit(tl.flatten())),"ci":bootstrap_ci(ty,p),"temperature":temp,"threshold":threshold,"feature_names":names,"limitations":["Small FNA feature dataset; sample-level independence only"],**stats}
    save_result(out,{"id":run_id,"dataset":"wisconsin","status":"completed","models":[record],"split_sizes":{k:len(v) for k,v in split.items()},"seed":seed})
    (out/"splits.json").write_text(json.dumps({k:v.tolist() for k,v in split.items()}))
    return out

def make_model(architecture,classes=3,size=224,channels=1):
    from models.breastnet_cnn import BreastNetCNN
    from models.unet import UNet
    from models.vision_transformer import VisionTransformer
    from models.detector import LesionDetector
    from models.pathology_net import PathologyNet
    from models.mri_encoder import MRIEncoder
    from models.multiview_mammo import MultiViewMammo
    from models.breastfusion_mini import BreastFusionMini
    from models.breastfm_mini import BreastFMMini
    factories={"cnn":lambda:BreastNetCNN(channels,classes),"unet":lambda:UNet(channels),"vit":lambda:VisionTransformer(channels,classes,size=size),"detector":lambda:LesionDetector(classes),"pathology":lambda:PathologyNet(classes),"mri25d":lambda:MRIEncoder(classes),"mri3d":lambda:MRIEncoder(classes,"3d"),"multiview":lambda:MultiViewMammo(classes),"fusion":lambda:BreastFusionMini(classes=classes),"foundation":lambda:BreastFMMini(classes=classes)}
    return factories[architecture]()

def imaging(dataset,architecture,config):
    seed=config.get("seed",42);seed_everything(seed)
    index=ROOT/f"data/processed/{dataset}/index.json"
    if not index.exists():raise ValueError("Dataset unavailable. Acquire or import a verified index first")
    quality=audit_index(index);records=json.loads(index.read_text())
    if quality["corrupted_files"] or quality["invalid_annotations"]:raise ValueError("Resolve corrupted files/invalid annotations before training")
    splits=split_records(records,seed)
    classes=len({r["label"] for r in records})
    if set(r["label"] for r in records)!=set(range(classes)):raise ValueError("Class labels must be contiguous 0..C-1")
    task="segmentation" if architecture=="unet" else "detection" if architecture=="detector" else "multiview" if architecture=="multiview" else "classification"
    if task=="detection":
        detection_labels={c for r in records for c in r.get("box_labels",[])}
        if not detection_labels or detection_labels!=set(range(len(detection_labels))):raise ValueError("Detection needs contiguous annotated lesion classes")
        classes=len(detection_labels)
    if task=="multiview":classes=max(v for r in records for v in r["breast_labels"])+1
    channels=3 if dataset=="breakhis" or architecture=="pathology" else 1
    size=config.get("size",224)
    if dataset in {"cbis_ddsm","vindr_mammo"} and not config.get("lesion_patches"):
        raise ValueError("Mammography requires indexed high-resolution lesion patches; set lesion_patches after review")
    structured=architecture in {"mri25d","mri3d","multiview","fusion"}
    if architecture=="foundation":raise ValueError("Use scripts.pretrain for self-supervised foundation training, then explicit downstream fine-tuning")
    if structured:
        from datasets.structured import StructuredDataset
        from preprocessing.clinical import ClinicalTransform
        transform=ClinicalTransform().fit([records[i] for i in splits["train"]]) if architecture=="fusion" else None
        datasets={k:StructuredDataset([records[i] for i in idx],architecture,size,transform) for k,idx in splits.items()}
    else:
        datasets={k:ImageDataset([records[i] for i in idx],size,task,k=="train",channels) for k,idx in splits.items()}
    def detection_collate(batch):return torch.stack([b[0] for b in batch]),[b[1] for b in batch]
    loaders={k:DataLoader(ds,batch_size=config.get("batch_size",8),shuffle=k=="train",num_workers=0,collate_fn=detection_collate if task=="detection" else None) for k,ds in datasets.items()}
    run_id,out=new_run(f"{dataset}-{architecture}")
    (out/"splits.json").write_text(json.dumps({k:[records[i]["sample_id"] for i in idx] for k,idx in splits.items()},indent=2))
    model=make_model(architecture,classes,size,channels)
    if structured and architecture=="fusion":
        from models.breastfusion_mini import BreastFusionMini
        model=BreastFusionMini(len(transform.numerical),tuple(len(transform.categories[k]) for k in transform.categorical),classes)
        joblib.dump(transform,out/"clinical.joblib")
    stats=train(model,loaders["train"],loaders["val"],out,config,task)
    device=str(get_device(config.get("device","auto")));temp=1.;threshold=.5
    if task in {"classification","multiview"}:
        vl,vy=collect(model,loaders["val"],device);tl,ty=collect(model,loaders["test"],device)
        if task=="multiview":
            vl,vy=vl.reshape(-1,classes),vy.reshape(-1);tl,ty=tl.reshape(-1,classes),ty.reshape(-1)
            vl,vy=vl[vy>=0],vy[vy>=0];tl,ty=tl[ty>=0],ty[ty>=0]
        temp=fit_temperature(vl,vy);probs=softmax(tl/temp,axis=1)
        metrics=classification_metrics(ty,probs)
    elif task=="segmentation":
        scores=[]
        with torch.no_grad():
            for x,y in loaders["test"]:
                pred=model(x.to(device)).sigmoid().cpu().numpy()>=.5
                scores += [segmentation_metrics(p[0],t[0].numpy()) for p,t in zip(pred,y)]
        metrics={k:float(np.mean([s[k] for s in scores if s[k] is not None])) if any(s[k] is not None for s in scores) else None for k in ["dice","iou","pixel_sensitivity","pixel_specificity","hausdorff"]}
        metrics.update(n=len(scores),distance_unit="pixels; no physical dimensions inferred")
        foreground=[s for s in scores if s["pixel_sensitivity"] is not None]
        empty=[s for s in scores if s["pixel_sensitivity"] is None]
        metrics.update(foreground_cases=len(foreground),empty_reference_cases=len(empty),foreground_dice=float(np.mean([s["dice"] for s in foreground])) if foreground else None,empty_mask_dice=float(np.mean([s["dice"] for s in empty])) if empty else None)
    else:
        from evaluation.detection import detection_metrics
        predictions=[];targets=[]
        with torch.no_grad():
            for x,y in loaders["test"]:
                predictions += [{k:v.cpu().tolist() for k,v in p.items()} for p in model.predict(x.to(device),threshold=.01)];targets+=y
        metrics=detection_metrics(predictions,targets)
    name={"cnn":"BreastNet-CNN","unet":"U-Net","vit":"Vision Transformer","pathology":"PathologyNet","detector":"Lesion FPN","mri25d":"MRI 2.5D","mri3d":"MRI 3D","fusion":"BreastFusion-Mini","multiview":"Multi-view mammography"}[architecture]
    record={"id":run_id+"__"+architecture,"run_id":run_id,"name":name,"family":architecture,"dataset":dataset,"task":task,"path":(out/"best.pt").relative_to(ROOT).as_posix(),"version":"0.1.0","size":size,"channels":channels,"classes":classes,"temperature":temp,"threshold":threshold,"metrics":metrics,"limitations":[quality["patient_independence"],"Subset development experiment; no external validation","Heatmaps do not establish clinical reasoning; calibrated scores are research outputs"],**stats}
    save_result(out,{"id":run_id,"dataset":dataset,"status":"completed","models":[record],"seed":seed,"split_sizes":{k:len(v) for k,v in splits.items()},"quality":quality,"experiment_scope":"subset development"})
    return out

