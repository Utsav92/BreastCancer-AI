import torch
from torch import nn
from torch.nn import functional as F
from models.blocks import Encoder, AttentionPool

class PathologyNet(nn.Module):
    """Multiscale patch encoding + attention MIL. Input [B,P,3,H,W]."""
    def __init__(self,classes=2):
        super().__init__()
        self.encoder=Encoder(3,(24,48,96,192))
        self.project=nn.Linear(384,192)
        self.pool=AttentionPool(192)
        self.head=nn.Linear(192,classes)
    def forward(self,x,present=None):
        if x.ndim==4:x=x[:,None]
        b,p,c,h,w=x.shape
        flat=x.reshape(b*p,c,h,w)
        fine=self.encoder(flat)
        coarse=self.encoder(F.interpolate(flat,scale_factor=.5,mode="bilinear",align_corners=False))
        z=self.project(torch.cat([fine,coarse],1)).reshape(b,p,-1)
        z,self.attention=self.pool(z,present)
        return self.head(z)

