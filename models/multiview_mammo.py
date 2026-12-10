import torch
from torch import nn
from models.blocks import Encoder,AttentionPool

class MultiViewMammo(nn.Module):
    """Order L-CC, R-CC, L-MLO, R-MLO. Returns separate left/right assessments."""
    def __init__(self,classes=5):
        super().__init__()
        self.encoder=Encoder(1,(24,48,96,192))
        self.view=nn.Embedding(2,192)
        self.side=nn.Embedding(2,192)
        self.fusion=nn.TransformerEncoder(nn.TransformerEncoderLayer(192,4,384,.1,batch_first=True),2,enable_nested_tensor=False)
        self.pool=AttentionPool(192)
        self.head=nn.Linear(192,classes)
    def forward(self,x,present):
        b,v,c,h,w=x.shape
        if v!=4 or not present.any(1).all():raise ValueError("Four view slots and at least one present view required")
        z=self.encoder(x.reshape(b*v,c,h,w)).reshape(b,4,-1)
        ids=torch.arange(4,device=x.device)
        z=z+self.view(ids//2)[None]+self.side(ids%2)[None]
        z=self.fusion(z,src_key_padding_mask=~present)
        outputs=[]
        for side in [0,1]:
            mask=present[:,side::2]
            # A missing breast has no prediction. Caller must mask its loss.
            safe=mask.clone(); safe[~safe.any(1),0]=True
            pooled,_=self.pool(z[:,side::2],safe)
            outputs.append(self.head(pooled).masked_fill(~mask.any(1)[:,None],0))
        return torch.stack(outputs,1)

