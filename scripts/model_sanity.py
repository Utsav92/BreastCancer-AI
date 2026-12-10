"""Tiny-batch learning checks with synthetic tensors, kept out of scientific model ledgers."""
import json
import time
import torch
from datetime import datetime,timezone
from datasets.registry import ROOT
from training.experiments import make_model
from models.tabular_mlp import TabularMLP
from models.breastfusion_mini import BreastFusionMini
from models.multiview_mammo import MultiViewMammo
from models.breastfm_mini import BreastFMMini
from models.detector import detection_loss
from evaluation.losses import segmentation_loss
from training.device import seed_everything

def run():
    seed_everything(42);rows=[]
    for architecture in ["mlp","cnn","vit","unet","detector","pathology","mri25d","mri3d","multiview","fusion","foundation"]:
        seed_everything(42)
        if architecture=="mlp":model=TabularMLP();x=torch.randn(4,30);target=torch.tensor([0.,1.,0.,1.])
        elif architecture=="fusion":model=BreastFusionMini(classes=3);x=(torch.randn(2,1,32,32),torch.randn(2,8),torch.zeros(2,2,dtype=torch.long),torch.ones(2,2,dtype=torch.bool));target=torch.tensor([0,1])
        elif architecture=="multiview":model=MultiViewMammo(3);x=(torch.randn(2,4,1,32,32),torch.ones(2,4,dtype=torch.bool));target=torch.tensor([[0,1],[1,0]])
        elif architecture=="foundation":model=BreastFMMini(classes=3);x={"ultrasound":torch.randn(2,1,32,32)};target=torch.tensor([0,1])
        else:
            model=make_model(architecture,3,32,3 if architecture=="pathology" else 1)
            x=torch.randn(2,2,3,32,32) if architecture=="pathology" else torch.randn(2,1,8,16,16) if architecture=="mri3d" else torch.randn(2,3,1,32,32) if architecture=="mri25d" else torch.randn(2,1,32,32)
            target=torch.tensor([0,1])
        if architecture=="unet":target=torch.zeros(2,1,32,32);target[:,:,8:20,10:22]=1
        if architecture=="detector":target=[{"boxes":torch.tensor([[.25,.25,.75,.75]]),"labels":torch.tensor([1])} for _ in range(2)]
        optimizer=torch.optim.Adam(model.parameters(),lr=.002);losses=[];started=time.perf_counter()
        for step in range(24):
            model.train();optimizer.zero_grad();output=model(*x) if isinstance(x,tuple) else model(x)
            if architecture=="unet":loss=segmentation_loss(output,target)
            elif architecture=="detector":loss=detection_loss(output,target)
            elif architecture=="mlp":loss=torch.nn.functional.binary_cross_entropy_with_logits(output.flatten(),target)
            else:loss=torch.nn.functional.cross_entropy(output.reshape(-1,3),target.reshape(-1))
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(float(loss.detach()))
        passed=sum(losses[-3:])/3<sum(losses[:3])/3
        rows.append({"architecture":architecture,"status":"passed" if passed else "failed","initial_mean_loss":sum(losses[:3])/3,"final_mean_loss":sum(losses[-3:])/3,"steps":len(losses),"seconds":time.perf_counter()-started,"data":"SYNTHETIC implementation sanity fixture; no medical evidence"})
        print(rows[-1],flush=True)
    receipt={"created_at":datetime.now(timezone.utc).isoformat(),"checks":rows,"scope":"Synthetic tiny-batch loss reduction; no clinical training results"}
    (ROOT/"docs/model-sanity-results.json").write_text(json.dumps(receipt,indent=2))
    if not all(r["status"]=="passed" for r in rows):raise RuntimeError("Some architectures did not learn the tiny synthetic batch")
if __name__=="__main__":run()

