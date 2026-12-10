import numpy as np
import torch
from models.detector import box_iou

def detection_metrics(predictions,targets,iou_threshold=.5):
    """Class-aware lesion matching; AP uses all scored predictions (no test threshold tuning)."""
    total=sum(len(t["boxes"]) for t in targets)
    classes=sorted({int(c) for t in targets for c in t["labels"]})
    rows=[]; aps=[]
    for c in classes:
        candidates=[]; truth={}
        for image,(pred,gt) in enumerate(zip(predictions,targets)):
            g=torch.as_tensor(gt["boxes"],dtype=torch.float32).reshape(-1,4)
            labels=np.asarray(gt["labels"])
            truth[image]=g[labels==c]
            for box,score,label in zip(pred["boxes"],pred["scores"],pred["labels"]):
                if int(label)==c:candidates.append((float(score),image,torch.as_tensor(box).float()))
        used={i:set() for i in truth}; class_rows=[]
        for score,image,box in sorted(candidates,key=lambda r:r[0],reverse=True):
            boxes=truth[image]
            match=False
            if len(boxes):
                overlaps=box_iou(box[None],boxes)[0]
                for idx in used[image]:overlaps[idx]=-1
                val,idx=overlaps.max(0)
                if val>=iou_threshold:used[image].add(int(idx));match=True
            class_rows.append((score,int(match))); rows.append((score,int(match)))
        positives=sum(len(v) for v in truth.values())
        if positives:
            tp=np.cumsum([r[1] for r in class_rows]); fp=np.cumsum([1-r[1] for r in class_rows])
            recall=tp/positives; precision=tp/np.maximum(tp+fp,1)
            ap=np.mean([max(precision[recall>=r],default=0) for r in np.linspace(0,1,101)])
            aps.append(float(ap))
    rows.sort(reverse=True)
    tp=np.cumsum([r[1] for r in rows]); fp=np.cumsum([1-r[1] for r in rows])
    return {"n":len(targets),"reference_lesions":total,"map_50":float(np.mean(aps)) if aps else None,"iou_threshold":iou_threshold,"lesion_sensitivity":float(tp[-1]/total) if total and len(tp) else 0.,"false_positives_per_image":float(fp[-1]/max(len(targets),1)) if len(fp) else 0.,"froc":{"x":(fp/max(len(targets),1)).tolist(),"y":(tp/max(total,1)).tolist()},"limitation":"Lesion localization; does not establish patient-level diagnosis"}

