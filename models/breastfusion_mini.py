import torch
from torch import nn
from models.blocks import Encoder

class BreastFusionMini(nn.Module):
    """Genuine paired records only. clinical contains standardized numerical inputs."""
    def __init__(self,numerical=8,categories=(4,3),classes=2,fusion="gated"):
        super().__init__()
        self.fusion=fusion
        self.image=Encoder(1,(24,48,96,192))
        self.embeddings=nn.ModuleList([nn.Embedding(n+1,16) for n in categories])
        self.clinical=nn.Sequential(nn.Linear(numerical+16*len(categories),192),nn.ReLU(),nn.Dropout(.2),nn.Linear(192,192))
        self.gate=nn.Linear(384,192)
        self.cross=nn.MultiheadAttention(192,4,batch_first=True)
        self.head=nn.Linear(384 if fusion=="concat" else 192,classes)
    def forward(self,image,numerical,categorical,present):
        if present.shape!=(len(image),2) or not present.any(1).all():raise ValueError("At least one modality must be present per case")
        image=torch.where(present[:,0,None,None,None],image,torch.zeros_like(image))
        numerical=torch.where(present[:,1,None],numerical,torch.zeros_like(numerical))
        categorical=torch.where(present[:,1,None],categorical,torch.zeros_like(categorical))
        a=self.image(image)*present[:,0,None]
        parts=[numerical]+[emb(categorical[:,i]) for i,emb in enumerate(self.embeddings)]
        b=self.clinical(torch.cat(parts,1))*present[:,1,None]
        if self.fusion=="concat":z=torch.cat([a,b],1)
        elif self.fusion=="cross_attention":
            tokens=torch.stack([a,b],1)
            z,_=self.cross(tokens,tokens,tokens,key_padding_mask=~present)
            z=(z*present[:,:,None]).sum(1)/present.sum(1,keepdim=True)
        else:
            gate=self.gate(torch.cat([a,b],1)).sigmoid()
            gate=torch.where(~present[:,0,None],torch.zeros_like(gate),gate)
            gate=torch.where(~present[:,1,None],torch.ones_like(gate),gate)
            z=gate*a+(1-gate)*b
        return self.head(z)

