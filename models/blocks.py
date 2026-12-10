import torch
from torch import nn

class ConvBlock(nn.Module):
    def __init__(self,cin,cout,stride=1,dropout=.05):
        super().__init__()
        self.main=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.GroupNorm(8 if cout%8==0 else 1,cout),nn.GELU(),nn.Dropout2d(dropout),nn.Conv2d(cout,cout,3,1,1,bias=False),nn.GroupNorm(8 if cout%8==0 else 1,cout))
        self.skip=nn.Conv2d(cin,cout,1,stride,bias=False) if cin!=cout or stride!=1 else nn.Identity()
    def forward(self,x):
        return torch.nn.functional.gelu(self.main(x)+self.skip(x))

class Encoder(nn.Module):
    def __init__(self,channels=1,widths=(32,64,128,256)):
        super().__init__()
        self.stages=nn.ModuleList([ConvBlock(a,b,2) for a,b in zip((channels,*widths[:-1]),widths)])
        self.dim=widths[-1]
    def features(self,x):
        result=[]
        for stage in self.stages:
            x=stage(x); result.append(x)
        return result
    def forward(self,x):
        return self.features(x)[-1].mean((2,3))

class AttentionPool(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(dim,dim//2),nn.Tanh(),nn.Linear(dim//2,1))
    def forward(self,x,present=None):
        scores=self.score(x).squeeze(-1)
        if present is not None:
            if not present.any(1).all(): raise ValueError("At least one input per case must be present")
            scores=scores.masked_fill(~present, float("-inf"))
        weights=scores.softmax(1)
        return (x*weights.unsqueeze(-1)).sum(1),weights

