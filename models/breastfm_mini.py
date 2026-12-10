import torch
from torch import nn
from models.blocks import Encoder

class BreastFMMini(nn.Module):
    """Compact experimental representation model; no clinical foundation-model claim."""
    def __init__(self,modalities=("ultrasound","mammography","histopathology","mri"),dim=256,classes=3):
        super().__init__()
        self.modalities=list(modalities)
        self.encoders=nn.ModuleDict({m:Encoder(3 if m=="histopathology" else 1) for m in modalities})
        self.project=nn.Linear(256,dim)
        self.modality=nn.Embedding(len(modalities),dim)
        self.fusion=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*4,.1,batch_first=True),4,enable_nested_tensor=False)
        self.classifier=nn.Linear(dim,classes)
        self.reconstruction=nn.Linear(dim,32*32)
        self.pixel_heads=nn.ModuleDict({m:nn.Conv2d(256,1,1) for m in modalities})
        self.box_head=nn.Linear(dim,4)
    def encode(self,inputs,present=None):
        if not inputs:raise ValueError("At least one actual modality is required")
        tokens=[]
        for m,x in inputs.items():
            idx=self.modalities.index(m)
            tokens.append(self.project(self.encoders[m](x))+self.modality.weight[idx])
        z=torch.stack(tokens,1)
        if present is not None and not present.any(1).all():raise ValueError("All modalities missing")
        z=self.fusion(z,src_key_padding_mask=~present if present is not None else None)
        if present is not None:return (z*present[:,:,None]).sum(1)/present.sum(1,keepdim=True)
        return z.mean(1)
    def forward(self,inputs,present=None,task="classification"):
        z=self.encode(inputs,present)
        if task=="reconstruction":return self.reconstruction(z).reshape(-1,1,32,32)
        if task=="localization":return self.box_head(z).sigmoid()
        if task=="embedding":return nn.functional.normalize(z,dim=1)
        if task=="segmentation":
            m=next(iter(inputs)); x=inputs[m]
            return nn.functional.interpolate(self.pixel_heads[m](self.encoders[m].features(x)[-1]),size=x.shape[-2:],mode="bilinear",align_corners=False)
        return self.classifier(z)

