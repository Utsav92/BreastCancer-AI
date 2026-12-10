import torch
from torch import nn
from torch.nn import functional as F
from models.blocks import ConvBlock

class UNet(nn.Module):
    def __init__(self,channels=1,classes=1,width=16,attention=False):
        super().__init__()
        ws=[width*2**i for i in range(5)]
        self.enc=nn.ModuleList([ConvBlock(a,b) for a,b in zip([channels]+ws[:-1],ws)])
        self.dec=nn.ModuleList([ConvBlock(ws[i]+ws[i-1],ws[i-1]) for i in range(4,0,-1)])
        self.gates=nn.ModuleList([nn.Conv2d(ws[i-1],1,1) for i in range(4,0,-1)]) if attention else None
        self.head=nn.Conv2d(width,classes,1)
    def forward(self,x):
        skips=[]
        for i,block in enumerate(self.enc):
            if i:x=F.max_pool2d(x,2)
            x=block(x); skips.append(x)
        for i,block in enumerate(self.dec):
            skip=skips[-2-i]
            if self.gates is not None:skip=skip*self.gates[i](skip).sigmoid()
            x=block(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False),skip],1))
        return self.head(x)

