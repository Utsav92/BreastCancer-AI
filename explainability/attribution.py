import numpy as np
import torch
from torch.nn import functional as F

def grad_cam(model,layer,x,class_index=None,plus=False):
    activations=[];gradients=[]
    h1=layer.register_forward_hook(lambda m,i,o:activations.append(o))
    h2=layer.register_full_backward_hook(lambda m,gi,go:gradients.append(go[0]))
    try:
        model.eval();model.zero_grad(set_to_none=True)
        logits=model(x)
        target=int(logits[0].argmax()) if class_index is None else class_index
        logits[:,target].sum().backward()
        a,g=activations[-1],gradients[-1]
        if plus:
            g2,g3=g.square(),g.pow(3)
            alpha=g2/(2*g2+(a*g3).sum((2,3),keepdim=True)+1e-8)
            weights=(alpha*g.relu()).sum((2,3),keepdim=True)
        else:weights=g.mean((2,3),keepdim=True)
        heat=F.relu((weights*a).sum(1,keepdim=True))
        heat=F.interpolate(heat,size=x.shape[-2:],mode="bilinear",align_corners=False)
        heat=heat/(heat.flatten(1).amax(1)[:,None,None,None]+1e-8)
        return heat.detach().cpu().numpy()
    finally:h1.remove();h2.remove()

def integrated_gradients(model,x,class_index,steps=32,baseline=None):
    base=torch.zeros_like(x) if baseline is None else baseline
    gradients=[];model.eval()
    for alpha in torch.linspace(0,1,steps,device=x.device):
        z=(base+alpha*(x-base)).detach().requires_grad_(True)
        score=model(z)[:,class_index].sum()
        gradients.append(torch.autograd.grad(score,z)[0])
    # Trapezoidal integration, not an unweighted endpoint average.
    grads=torch.stack(gradients)
    attribution=(x-base)*((grads[:-1]+grads[1:])/2).mean(0)
    return attribution.detach().cpu().numpy()

def occlusion(model,x,class_index,patch=32):
    model.eval()
    with torch.no_grad():
        reference=model(x).softmax(1)[:,class_index]
        heat=torch.zeros_like(x[:,0:1]);count=torch.zeros_like(heat)
        for y in range(0,x.shape[-2],patch):
            for z in range(0,x.shape[-1],patch):
                altered=x.clone();altered[:,:,y:y+patch,z:z+patch]=0
                diff=reference-model(altered).softmax(1)[:,class_index]
                heat[:,:,y:y+patch,z:z+patch]+=diff[:,None,None,None]
                count[:,:,y:y+patch,z:z+patch]+=1
    return (heat/count.clamp(min=1)).cpu().numpy()

def explanation_consistency(model,layer,x):
    a=grad_cam(model,layer,x).ravel()
    b=grad_cam(model,layer,torch.flip(x,[-1]))
    b=np.flip(b,-1).ravel()
    return {"horizontal_flip_correlation":float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None,"limitation":"Transformation stability alone does not establish explanation correctness"}

