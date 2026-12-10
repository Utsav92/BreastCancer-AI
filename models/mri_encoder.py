import torch
from torch import nn
from models.blocks import Encoder,AttentionPool

class MRIEncoder(nn.Module):
    def __init__(self,classes=2,mode="2.5d"):
        super().__init__()
        self.mode=mode
        if mode=="3d":
            self.encoder=nn.Sequential(nn.Conv3d(1,16,3,2,1),nn.GroupNorm(4,16),nn.GELU(),nn.Conv3d(16,32,3,2,1),nn.GroupNorm(8,32),nn.GELU(),nn.Conv3d(32,64,3,2,1),nn.GELU(),nn.AdaptiveAvgPool3d(1),nn.Flatten(),nn.Linear(64,192))
        else:self.encoder=Encoder(1,(24,48,96,192))
        self.pool=AttentionPool(192)
        self.head=nn.Linear(192,classes)
    def forward(self,x):
        if self.mode=="3d":z=self.encoder(x)
        elif x.ndim==5:
            b,s,c,h,w=x.shape
            z=self.encoder(x.reshape(b*s,c,h,w)).reshape(b,s,-1)
            z,_=self.pool(z)
        else:z=self.encoder(x)
        return self.head(z)

