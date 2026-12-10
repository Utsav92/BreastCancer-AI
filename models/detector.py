import torch
from torch import nn
from torch.nn import functional as F
from models.blocks import Encoder

def box_iou(a,b):
    intersection=(torch.minimum(a[:,None,2:],b[None,:,2:])-torch.maximum(a[:,None,:2],b[None,:,:2])).clamp(min=0).prod(-1)
    area_a=(a[:,2:]-a[:,:2]).clamp(min=0).prod(-1)
    area_b=(b[:,2:]-b[:,:2]).clamp(min=0).prod(-1)
    return intersection/(area_a[:,None]+area_b[None]-intersection+1e-8)

def nms(boxes,scores,threshold=.4):
    # Pure CPU NMS also works when accelerator torchvision NMS kernels are unavailable.
    boxes,scores=boxes.detach().cpu(),scores.detach().cpu()
    order=scores.argsort(descending=True); keep=[]
    while order.numel():
        i=order[0]; keep.append(int(i))
        if len(order)==1:break
        order=order[1:][box_iou(boxes[i:i+1],boxes[order[1:]])[0]<=threshold]
    return torch.tensor(keep,dtype=torch.long)

class LesionDetector(nn.Module):
    """Three-level anchor-free FPN detector. Boxes normalized to [0,1]."""
    def __init__(self,classes=2):
        super().__init__()
        self.classes=classes
        self.encoder=Encoder()
        self.lateral=nn.ModuleList([nn.Conv2d(c,64,1) for c in (64,128,256)])
        self.smooth=nn.ModuleList([nn.Conv2d(64,64,3,1,1) for _ in range(3)])
        self.objectness=nn.Conv2d(64,1,3,1,1)
        self.classification=nn.Conv2d(64,classes,3,1,1)
        self.regression=nn.Conv2d(64,4,3,1,1)
    def forward(self,x):
        features=self.encoder.features(x)[1:]
        pyramid=[l(f) for l,f in zip(self.lateral,features)]
        for i in [1,0]:pyramid[i]=pyramid[i]+F.interpolate(pyramid[i+1],size=pyramid[i].shape[-2:],mode="nearest")
        result=[]
        for level,p in enumerate(pyramid):
            p=F.gelu(self.smooth[level](p))
            h,w=p.shape[-2:]
            yy,xx=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing="ij")
            centers=torch.stack([(xx+.5)/w,(yy+.5)/h],-1).reshape(-1,2)
            distances=F.softplus(self.regression(p).permute(0,2,3,1).reshape(len(x),-1,4))/max(h,w)
            boxes=torch.cat([centers[None]-distances[:,:,:2],centers[None]+distances[:,:,2:]],-1).clamp(0,1)
            result.append({"objectness":self.objectness(p).flatten(2).squeeze(1),"logits":self.classification(p).flatten(2).transpose(1,2),"boxes":boxes,"centers":centers,"level":level})
        return result
    def predict(self,x,threshold=.25):
        levels=self(x); outputs=[]
        for i in range(len(x)):
            obj=torch.cat([l["objectness"][i].sigmoid() for l in levels])
            probs=torch.cat([l["logits"][i].softmax(-1) for l in levels])
            scores,labels=probs.max(-1); scores=scores*obj
            boxes=torch.cat([l["boxes"][i] for l in levels])
            candidates=scores>=threshold
            boxes,scores,labels=boxes[candidates],scores[candidates],labels[candidates]
            # Limit quadratic CPU NMS and use per-class suppression.
            top=scores.argsort(descending=True)[:300]
            boxes,scores,labels=boxes[top],scores[top],labels[top]
            keep=[]
            for c in labels.unique():
                idx=(labels==c).nonzero().flatten()
                keep.extend(idx.cpu()[nms(boxes[idx],scores[idx])].tolist())
            keep=torch.tensor(keep,dtype=torch.long,device=x.device)
            outputs.append({"boxes":boxes[keep],"scores":scores[keep],"labels":labels[keep]})
        return outputs

def detection_loss(levels,targets):
    total=levels[0]["objectness"].sum()*0
    for l in levels:
        for i,t in enumerate(targets):
            centers=l["centers"]; gt=t["boxes"].to(centers.device)
            positive=torch.zeros(len(centers),dtype=torch.bool,device=centers.device)
            matched=torch.zeros(len(centers),dtype=torch.long,device=centers.device)
            if len(gt):
                inside=((centers[:,None]>=gt[None,:,:2])&(centers[:,None]<=gt[None,:,2:])).all(-1)
                # Assign each size to one pyramid level to avoid duplicate positives.
                size=(gt[:,2:]-gt[:,:2]).amax(-1)
                eligible=(size<.15) if l["level"]==0 else ((size>=.15)&(size<.4) if l["level"]==1 else size>=.4)
                area=(gt[:,2:]-gt[:,:2]).prod(-1)[None].expand(len(centers),-1).clone()
                area[~(inside&eligible[None])]=float("inf")
                best,matched=area.min(-1); positive=torch.isfinite(best)
            logits=l["objectness"][i]
            ce=F.binary_cross_entropy_with_logits(logits,positive.float(),reduction="none")
            p=logits.sigmoid(); pt=torch.where(positive,p,1-p)
            total=total+((1-pt)**2*ce).sum()/positive.sum().clamp(min=1)
            if positive.any():
                total=total+F.cross_entropy(l["logits"][i,positive],t["labels"].to(centers.device)[matched[positive]])
                total=total+5*F.smooth_l1_loss(l["boxes"][i,positive],gt[matched[positive]])
    return total/(len(levels)*len(targets))

