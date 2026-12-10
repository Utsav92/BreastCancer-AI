import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize_scalar

def fit_temperature(logits,labels):
    x=torch.as_tensor(logits,dtype=torch.float64);y=torch.as_tensor(labels)
    def objective(log_t):
        z=x/np.exp(log_t)
        return float(F.binary_cross_entropy_with_logits(z.reshape(-1),y.double()) if z.ndim==1 or z.shape[-1]==1 else F.cross_entropy(z,y.long()))
    fit=minimize_scalar(objective,bounds=(-3,3),method="bounded")
    return float(np.exp(fit.x))

def mc_dropout(model,x,passes=20):
    model.eval()
    for layer in model.modules():
        if isinstance(layer,(torch.nn.Dropout,torch.nn.Dropout2d)):layer.train()
    with torch.no_grad():samples=torch.stack([probabilities(model(x)) for _ in range(passes)])
    model.eval()
    return samples.mean(0),samples.std(0)

def ensemble(models,x):
    with torch.no_grad():
        predictions=torch.stack([probabilities(model.eval()(x)) for model in models])
    return predictions.mean(0),predictions.std(0)

def probabilities(logits):
    if logits.shape[-1]==1:
        p=logits.sigmoid();return torch.cat([1-p,p],-1)
    return logits.softmax(-1)

