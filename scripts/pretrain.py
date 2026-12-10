"""Self-supervised, single-modality pretraining on true source images; no unpaired fusion."""
import argparse
import json
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from datasets.registry import ROOT,sha256
from datasets.imaging import ImageDataset
from preprocessing.splits import split_records
from preprocessing.quality import audit_index
from models.breastfm_mini import BreastFMMini
from evaluation.losses import contrastive_loss
from training.device import seed_everything,get_device
from training.engine import atomic_save
from training.experiments import new_run,save_result

def run(dataset="busi",epochs=3,objective="masked",checkpoint=None,fine_tune=False):
    seed_everything(42);device=get_device()
    index=ROOT/f"data/processed/{dataset}/index.json";audit_index(index)
    rows=json.loads(index.read_text());splits=split_records(rows)
    modality=rows[0]["modality"]
    if len({r["modality"] for r in rows})!=1:raise ValueError("This command requires one modality; paired contrastive training requires a separately verified paired cohort")
    loaders={k:DataLoader(ImageDataset([rows[i] for i in idx],128,channels=3 if modality=="histopathology" else 1),batch_size=4,shuffle=k=="train") for k,idx in splits.items()}
    model=BreastFMMini(classes=len({r["label"] for r in rows})).to(device)
    if checkpoint:model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
    run_id,out=new_run(dataset+"-foundation-"+("finetune" if fine_tune else objective))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4);history=[];best=float("inf")
    for epoch in range(epochs):
        losses=[]
        for phase in ["train","val"]:
            model.train(phase=="train");total=0.;count=0
            with torch.set_grad_enabled(phase=="train"):
                for x,y in loaders[phase]:
                    x,y=x.to(device),y.to(device);optimizer.zero_grad(set_to_none=True)
                    if fine_tune:loss=F.cross_entropy(model({modality:x}),y)
                    elif objective=="contrastive":
                        if len(x)<2:continue
                        # Two modest noisy views of the SAME image, never unrelated patients.
                        a=(x+.02*torch.randn_like(x)).clamp(0,1);b=(x+.02*torch.randn_like(x)).clamp(0,1)
                        loss=contrastive_loss(model({modality:a},task="embedding"),model({modality:b},task="embedding"))
                    else:
                        target=F.interpolate(x.mean(1,keepdim=True),(32,32),mode="area")
                        if objective=="masked":
                            mask=F.interpolate((torch.rand(len(x),1,8,8,device=device)>.6).float(),x.shape[-2:],mode="nearest")
                            corrupt=x*mask
                            missing=F.interpolate(1-mask,(32,32),mode="nearest")
                            error=(model({modality:corrupt},task="reconstruction")-target).square()*missing
                            loss=error.sum()/missing.sum().clamp(min=1)
                        else:
                            corrupt=(x+.1*torch.randn_like(x)).clamp(0,1)
                            loss=F.mse_loss(model({modality:corrupt},task="reconstruction"),target)
                    if phase=="train":loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                    total+=float(loss.detach())*len(x);count+=len(x)
            losses.append(total/max(count,1))
        history.append({"epoch":epoch+1,"train_loss":losses[0],"val_loss":losses[1]})
        if losses[1]<best:
            best=losses[1];atomic_save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"epoch":epoch,"objective":objective,"modality":modality},out/"best.pt")
        (out/"history.json").write_text(json.dumps(history,indent=2))
        print(history[-1],flush=True)
    result={"id":run_id,"dataset":dataset,"status":"completed","models":[],"objective":"supervised classification" if fine_tune else objective,"fine_tune":fine_tune,"initialization":"supplied pretrained checkpoint" if checkpoint else "random","source_checkpoint_sha256":sha256(ROOT/checkpoint) if checkpoint else None,"checkpoint":(out/"best.pt").relative_to(ROOT).as_posix(),"history":history,"parameters":sum(p.numel() for p in model.parameters()),"limitations":["Experimental representation model; no clinical foundation-model validation","Single-modality self-supervision; cross-modal contrastive learning not performed"]}
    if fine_tune:
        from evaluation.metrics import classification_metrics
        model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=True)["model"]);model.eval();probs=[];labels=[]
        with torch.no_grad():
            for x,y in loaders["test"]:probs.extend(model({modality:x.to(device)}).softmax(1).cpu().tolist());labels.extend(y.tolist())
        result["test_metrics"]=classification_metrics(labels,probs)
    save_result(out,result);return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",default="busi");p.add_argument("--epochs",type=int,default=3);p.add_argument("--objective",choices=["masked","contrastive","denoise"],default="masked");p.add_argument("--checkpoint");p.add_argument("--fine-tune",action="store_true");a=p.parse_args()
    print(run(a.dataset,a.epochs,a.objective,a.checkpoint,a.fine_tune))

