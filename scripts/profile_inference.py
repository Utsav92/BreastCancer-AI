import json
import time
import numpy as np
from datasets.registry import ROOT
from datasets.wisconsin import load
from inference.service import model_records,sample_records,predict_tabular,predict_image

if __name__=="__main__":
    x,_,split,_=load();sample=next(s for s in sample_records() if s["source"]=="busi");rows=[]
    for m in model_records():
        if m["dataset"]=="wisconsin":call=lambda:predict_tabular(m["id"],x[split["test"][0]].tolist())
        elif m["dataset"]=="busi":call=lambda:predict_image(m["id"],sample["sample_id"],m["task"])
        else:continue
        for _ in range(2):call()
        times=[]
        for _ in range(8):
            start=time.perf_counter();call();times.append((time.perf_counter()-start)*1000)
        rows.append({"model_id":m["id"],"model_name":m["name"],"device":"cpu","batch_size":1,"warmup":2,"repetitions":8,"median_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95)),"scope":"Local inference service including provenance and response serialization; no HTTP transport"})
    (ROOT/"docs/inference-profile.json").write_text(json.dumps(rows,indent=2));print(f"Profiled {len(rows)} real registered models on CPU")

