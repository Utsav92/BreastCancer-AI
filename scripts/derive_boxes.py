"""Derive localization targets from real reference masks; never claim expert box annotation."""
import json
import numpy as np
from scipy.ndimage import label,find_objects
from datasets.registry import ROOT
from preprocessing.medical import read_image
from preprocessing.quality import audit_index

if __name__=="__main__":
    index=ROOT/"data/processed/busi/index.json";rows=json.loads(index.read_text())
    for r in rows:
        if not r.get("mask"):raise ValueError("A reference mask is required, including normal empty masks")
        mask=np.array(read_image(ROOT/r["mask"]))>127
        components,n=label(mask)
        boxes=[]
        for component in find_objects(components):
            if component is None:continue
            y,x=component
            # Exclude tiny JPEG threshold speckles; provenance records this deterministic rule.
            if (components[y,x]>0).sum()<16:continue
            boxes.append([x.start,y.start,x.stop,y.stop])
        if r["class_name"]=="normal" and boxes:raise ValueError("Normal image has nonempty reference annotation; inspect source")
        r.update(boxes=boxes,box_labels=[r["label"]]*len(boxes),box_provenance="Connected components of public BUSI reference mask threshold>127; components<16 pixels removed. Derived research target, not expert bounding boxes.")
    index.write_text(json.dumps(rows,indent=2));audit_index(index)
    print(f"Recorded mask-derived bounding boxes for {len(rows)} BUSI research images")

