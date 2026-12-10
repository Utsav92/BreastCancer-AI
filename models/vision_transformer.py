import torch
from torch import nn

class TransformerBlock(nn.Module):
    def __init__(self,dim,heads,drop=.1):
        super().__init__()
        self.n1,self.n2=nn.LayerNorm(dim),nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,heads,dropout=drop,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(dim,dim*4),nn.GELU(),nn.Dropout(drop),nn.Linear(dim*4,dim),nn.Dropout(drop))
        self.last_attention=None
    def forward(self,x):
        z=self.n1(x)
        a,w=self.attn(z,z,z,need_weights=True,average_attn_weights=False)
        self.last_attention=w.detach()
        x=x+a
        return x+self.ff(self.n2(x))

class VisionTransformer(nn.Module):
    def __init__(self,channels=1,classes=2,size=224,patch=16,dim=192,depth=4,heads=4):
        super().__init__()
        if size%patch:raise ValueError("Image size must be divisible by patch size")
        self.size=size
        self.embed=nn.Conv2d(channels,dim,patch,patch)
        self.cls=nn.Parameter(torch.zeros(1,1,dim))
        self.pos=nn.Parameter(torch.randn(1,(size//patch)**2+1,dim)*.02)
        self.blocks=nn.Sequential(*[TransformerBlock(dim,heads) for _ in range(depth)])
        self.norm=nn.LayerNorm(dim)
        self.head=nn.Linear(dim,classes)
    def forward(self,x):
        if x.shape[-2:]!=(self.size,self.size):raise ValueError("Input size differs from configured ViT")
        z=self.embed(x).flatten(2).transpose(1,2)
        z=torch.cat([self.cls.expand(len(x),-1,-1),z],1)+self.pos
        return self.head(self.norm(self.blocks(z)[:,0]))

