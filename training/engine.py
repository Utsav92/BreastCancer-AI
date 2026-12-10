from __future__ import annotations
import csv
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from training.device import get_device,memory
from evaluation.losses import segmentation_loss
from models.detector import detection_loss

def atomic_save(data,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    torch.save(data,temp);os.replace(temp,path)

def forward_batch(model,x,task):
    if isinstance(x,dict):return model(**x)
    return model(x)

def to_device(x,device):
    if isinstance(x,dict):return {k:to_device(v,device) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [to_device(v,device) for v in x]
    return x.to(device)

def train(model,train_loader,val_loader,out,config,task="classification",resume=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    device=get_device(config.get("device","auto")); model.to(device)
    optimizer=(torch.optim.Adam if config.get("optimizer")=="adam" else torch.optim.AdamW)(model.parameters(),lr=config.get("lr",.001),weight_decay=config.get("weight_decay",1e-4))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=2,factor=.5)
    weight=torch.tensor(config["class_weights"],dtype=torch.float32,device=device) if config.get("class_weights") else None
    start=0;best=float("inf");bad=0;history=[]
    if resume:
        checkpoint=torch.load(resume,map_location="cpu",weights_only=True)
        if checkpoint.get("config")!=config or checkpoint.get("task")!=task:
            raise ValueError("Resume configuration/task differs from saved run")
        model.load_state_dict(checkpoint["model"]);optimizer.load_state_dict(checkpoint["optimizer"]);scheduler.load_state_dict(checkpoint["scheduler"])
        start=checkpoint["epoch"]+1;best=checkpoint["best"];bad=checkpoint["bad"];history=checkpoint["history"]
        torch.set_rng_state(checkpoint["torch_rng"])
        random.setstate(checkpoint["python_rng"])
        ns=checkpoint["numpy_rng"];np.random.set_state((ns[0],np.array(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4]))
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(out/"tensorboard"))
    except ImportError:writer=None
    accumulation=max(1,config.get("gradient_accumulation",1));started=time.perf_counter();peak=memory()["rss_mb"]
    def loss_fn(pred,y):
        if task=="segmentation":return segmentation_loss(pred,y.float())
        if task=="detection":return detection_loss(pred,y)
        if task=="multiview":
            flat_y=y.reshape(-1);flat_p=pred.reshape(-1,pred.shape[-1]);known=flat_y>=0
            if not known.any():raise ValueError("No supported breast-level labels in this batch")
            return nn.functional.cross_entropy(flat_p[known],flat_y[known])
        if pred.shape[-1]==1:return nn.functional.binary_cross_entropy_with_logits(pred.flatten(),y.float())
        return nn.functional.cross_entropy(pred,y,weight=weight)
    for epoch in range(start,config.get("epochs",20)):
        losses=[]
        for phase,loader in [("train",train_loader),("val",val_loader)]:
            model.train(phase=="train");total=0.;count=0;optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(phase=="train"):
                for step,(x,y) in enumerate(loader):
                    x,y=to_device(x,device),to_device(y,device)
                    pred=forward_batch(model,x,task);loss=loss_fn(pred,y)
                    if not torch.isfinite(loss):raise ValueError("Nonfinite training loss")
                    if phase=="train":
                        # Correct denominator for the final partial accumulation window.
                        window=min(accumulation,len(loader)-(step//accumulation)*accumulation)
                        (loss/window).backward()
                        if (step+1)%accumulation==0 or step+1==len(loader):
                            nn.utils.clip_grad_norm_(model.parameters(),config.get("gradient_clip",1.))
                            optimizer.step();optimizer.zero_grad(set_to_none=True)
                    batch=len(y)
                    total+=float(loss.detach())*batch;count+=batch
                    peak=max(peak,memory()["rss_mb"])
            losses.append(total/max(count,1))
        scheduler.step(losses[1])
        improved=losses[1]<best
        if improved:best=losses[1];bad=0
        else:bad+=1
        row={"epoch":epoch+1,"train_loss":losses[0],"val_loss":losses[1],"lr":optimizer.param_groups[0]["lr"],"elapsed_seconds":time.perf_counter()-started,"peak_rss_mb":peak}
        history.append(row)
        state=np.random.get_state()
        checkpoint={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"epoch":epoch,"best":best,"bad":bad,"history":history,"config":config,"task":task,"torch_rng":torch.get_rng_state(),"python_rng":random.getstate(),"numpy_rng":(state[0],state[1].tolist(),state[2],state[3],state[4])}
        atomic_save(checkpoint,out/"last.pt")
        if improved:atomic_save(checkpoint,out/"best.pt")
        (out/"history.json").write_text(json.dumps(history,indent=2))
        with (out/"history.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
        if writer:
            writer.add_scalars("loss",{"train":losses[0],"val":losses[1]},epoch+1)
        print(json.dumps(row),flush=True)
        if bad>=config.get("patience",7):break
    if writer:writer.close()
    model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=True)["model"])
    return {"history":history,"best_val_loss":best,"device":str(device),"peak_rss_mb":peak,"duration_seconds":time.perf_counter()-started,"parameters":sum(p.numel() for p in model.parameters()),"checkpoint_bytes":(out/"best.pt").stat().st_size}

def collect(model,loader,device="cpu"):
    model.eval().to(device);outputs=[];labels=[]
    with torch.no_grad():
        for x,y in loader:
            outputs.append(forward_batch(model,to_device(x,device),"classification").cpu());labels.append(y.cpu())
    return torch.cat(outputs).numpy(),torch.cat(labels).numpy()

