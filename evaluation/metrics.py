import numpy as np
from sklearn import metrics as m
from scipy.ndimage import binary_erosion, distance_transform_edt

def calibration(y,p,bins=10):
    y,p=np.asarray(y),np.asarray(p)
    confidence=p.max(1) if p.ndim==2 else p
    correct=(p.argmax(1)==y).astype(float) if p.ndim==2 else y
    points=[]; ece=0.
    for i in range(bins):
        keep=(confidence>=i/bins)&(confidence<(i+1)/bins if i<bins-1 else confidence<=1)
        if keep.any():
            observed=float(correct[keep].mean()); predicted=float(confidence[keep].mean())
            ece+=float(keep.mean())*abs(observed-predicted)
            points.append({"predicted":predicted,"observed":observed,"count":int(keep.sum())})
    return {"ece":ece,"reliability":points}

def classification_metrics(y,p,threshold=.5):
    y,p=np.asarray(y),np.asarray(p)
    binary=p.ndim==1 or p.shape[1]==2
    if p.ndim==2 and p.shape[1]==2:p=p[:,1]
    pred=(p>=threshold).astype(int) if binary else p.argmax(1)
    labels=list(range(2 if binary else p.shape[1]))
    cm=m.confusion_matrix(y,pred,labels=labels)
    result={"n":len(y),"accuracy":float(m.accuracy_score(y,pred)),"balanced_accuracy":float(m.balanced_accuracy_score(y,pred)),"precision":float(m.precision_score(y,pred,average="binary" if binary else "macro",zero_division=0)),"recall":float(m.recall_score(y,pred,average="binary" if binary else "macro",zero_division=0)),"f1":float(m.f1_score(y,pred,average="binary" if binary else "macro",zero_division=0)),"confusion_matrix":cm.tolist(),"threshold":threshold if binary else None,**calibration(y,p)}
    if binary:
        tn,fp,fn,tp=cm.ravel()
        result.update(sensitivity=float(tp/max(tp+fn,1)),specificity=float(tn/max(tn+fp,1)),brier=float(m.brier_score_loss(y,p)))
        if len(set(y))==2:
            fpr,tpr,_=m.roc_curve(y,p); precision,recall,_=m.precision_recall_curve(y,p)
            result.update(roc_auc=float(m.roc_auc_score(y,p)),pr_auc=float(m.average_precision_score(y,p)),roc={"x":fpr.tolist(),"y":tpr.tolist()},pr={"x":recall.tolist(),"y":precision.tolist()})
    else:
        result["brier"]=float(np.mean(np.sum((p-np.eye(p.shape[1])[y])**2,axis=1)))
        if len(set(y))==p.shape[1]:result["roc_auc"]=float(m.roc_auc_score(y,p,multi_class="ovr"))
    return result

def select_threshold(y,p):
    fpr,tpr,thresholds=m.roc_curve(y,p)
    finite=np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((tpr-fpr)[finite])])

def bootstrap_ci(y,p,groups=None,iterations=300,seed=42):
    y,p=np.asarray(y),np.asarray(p)
    groups=np.arange(len(y)) if groups is None else np.asarray(groups)
    unique=np.unique(groups); rng=np.random.default_rng(seed); scores=[]
    for _ in range(iterations):
        sample=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(unique,len(unique),replace=True)])
        if len(np.unique(y[sample]))==2:
            scores.append(m.roc_auc_score(y[sample],p[sample]))
    return {"metric":"roc_auc","lower":float(np.percentile(scores,2.5)) if scores else None,"upper":float(np.percentile(scores,97.5)) if scores else None,"iterations":iterations,"resampling_unit":"sample" if len(unique)==len(y) else "patient/group"}

def segmentation_metrics(pred,target,spacing=None):
    p,y=np.asarray(pred,dtype=bool),np.asarray(target,dtype=bool)
    tp=int((p&y).sum()); fp=int((p&~y).sum()); fn=int((~p&y).sum()); tn=int((~p&~y).sum())
    total=p.sum()+y.sum(); union=(p|y).sum()
    result={"dice":float(2*tp/total) if total else 1.,"iou":float(tp/union) if union else 1.,"pixel_sensitivity":tp/(tp+fn) if tp+fn else None,"pixel_specificity":tn/(tn+fp) if tn+fp else None,"hausdorff":None,"distance_unit":"physical spacing units" if spacing else "pixels"}
    if p.any() and y.any():
        bp=p^binary_erosion(p); by=y^binary_erosion(y)
        result["hausdorff"]=float(max(distance_transform_edt(~bp,sampling=spacing)[by].max(),distance_transform_edt(~by,sampling=spacing)[bp].max()))
    return result

def aggregate_patients(y,p,patient_ids):
    rows=[]
    for patient in sorted(set(patient_ids)):
        if not patient:raise ValueError("Cannot invent missing patient IDs for aggregation")
        idx=np.asarray(patient_ids)==patient
        labels=np.unique(np.asarray(y)[idx])
        if len(labels)!=1:raise ValueError("Inconsistent patient labels; define an appropriate task-specific aggregation")
        rows.append((patient,int(labels[0]),np.asarray(p)[idx].mean(0)))
    return rows

def subgroup_metrics(y,p,attributes,min_n=20):
    result={}
    for name,values in attributes.items():
        result[name]={}
        for value in set(values):
            mask=np.asarray(values)==value
            result[name][str(value)]=classification_metrics(np.asarray(y)[mask],np.asarray(p)[mask]) if mask.sum()>=min_n else {"n":int(mask.sum()),"status":"insufficient support"}
    return result

