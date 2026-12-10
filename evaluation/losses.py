import torch
from torch.nn import functional as F

def focal_loss(logits,targets,gamma=2,weight=None):
    ce=F.cross_entropy(logits,targets,weight=weight,reduction="none")
    pt=logits.softmax(1).gather(1,targets[:,None]).squeeze(1)
    return ((1-pt)**gamma*ce).mean()

def dice_loss(logits,targets):
    p=logits.sigmoid().flatten(1); y=targets.flatten(1)
    # Empty masks explicitly penalize any predicted foreground.
    dice=(2*(p*y).sum(1)+1)/(p.sum(1)+y.sum(1)+1)
    return 1-dice.mean()

def segmentation_loss(logits,targets):
    return F.binary_cross_entropy_with_logits(logits,targets)+dice_loss(logits,targets)

def tversky_loss(logits,targets,alpha=.3,beta=.7):
    p=logits.sigmoid().flatten(1); y=targets.flatten(1)
    tp=(p*y).sum(1); fp=(p*(1-y)).sum(1); fn=((1-p)*y).sum(1)
    return 1-((tp+1)/(tp+alpha*fp+beta*fn+1)).mean()

def contrastive_loss(a,b,temperature=.1):
    if len(a)<2:raise ValueError("Contrastive learning needs at least two independent examples")
    a,b=F.normalize(a,dim=1),F.normalize(b,dim=1)
    scores=a@b.T/temperature
    labels=torch.arange(len(a),device=a.device)
    return (F.cross_entropy(scores,labels)+F.cross_entropy(scores.T,labels))/2

