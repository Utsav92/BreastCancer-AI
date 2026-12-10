"""Exploratory corruption/OOD stress test, without a clinical OOD-safety claim."""
import json
import torch
import numpy as np
from datasets.registry import ROOT
from inference.service import model_records,load_model,sample_record,image_tensor
from evaluation.calibration import mc_dropout
from explainability.attribution import explanation_consistency
from training.device import seed_everything

if __name__=="__main__":
    seed_everything(42)
    record=next(m for m in model_records() if m["family"]=="cnn" and m["dataset"]=="busi")
    model=load_model(record["id"])
    split=json.loads((ROOT/"experiments"/record["run_id"]/"splits.json").read_text())["test"]
    x=torch.cat([image_tensor(sample_record(s),record) for s in split])
    rows=[]
    for name,values in [("source_test",x),("synthetic_uniform_noise",torch.rand_like(x)),("synthetic_darkening",x*.25),("synthetic_brightening",(x*1.5).clamp(0,1))]:
        with torch.no_grad():p=(model(values)/record.get("temperature",1)).softmax(1)
        rows.append({"condition":name,"samples":len(p),"mean_entropy":float(-(p*(p+1e-8).log()).sum(1).mean()),"abstention_rate":float((p.max(1).values<.65).float().mean())})
    mean,std=mc_dropout(model,x[:4],passes=10)
    consistency=explanation_consistency(model,model.encoder.stages[-1],x[:1])
    report={"model_id":record["id"],"conditions":rows,"mc_dropout":{"passes":10,"samples":4,"class_score_mean":mean.tolist(),"class_score_std":std.tolist(),"calibration":"Raw MC-dropout scores; not temperature calibrated"},"explanation_consistency":consistency,"limitation":"Synthetic corruption and random noise are software stress tests, not a validated medical OOD detector. Fixed abstention threshold is exploratory. No clinical risk probabilities or fairness claims."}
    (ROOT/"docs/uncertainty-results.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

