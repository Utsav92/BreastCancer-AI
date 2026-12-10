"""Exercise real saved inference artifacts and save an honest integration receipt."""
import json
import time
from datetime import datetime,timezone
from fastapi.testclient import TestClient
from backend.app import app
from datasets.registry import ROOT

def run():
    checks=[]
    with TestClient(app) as client:
        def check(name,path,payload=None):
            start=time.perf_counter();response=client.get(path) if payload is None else client.post(path,json=payload)
            response.raise_for_status();data=response.json();checks.append({"name":name,"status":"passed","http_status":response.status_code,"seconds":time.perf_counter()-start});return data
        for endpoint in ["health","datasets","experiments","metrics","volume-fixture"]:check(endpoint,"/api/"+endpoint)
        models=check("model registry","/api/models");samples=check("public sample registry","/api/research-samples")
        row=check("public FNA rows","/api/tabular-samples")["samples"][0]
        for model in [m for m in models if m["dataset"]=="wisconsin"]:
            check(model["name"]+" inference","/api/predict/tabular",{"model_id":model["id"],"values":row["values"]})
        sample=next(s for s in samples if s["source"]=="busi")
        for model in [m for m in models if m["dataset"]=="busi"]:
            endpoint="/api/segment" if model["task"]=="segmentation" else "/api/detect" if model["task"]=="detection" else "/api/predict/ultrasound"
            check(model["name"]+" public-sample inference",endpoint,{"model_id":model["id"],"sample_id":sample["sample_id"]})
            check(model["name"]+" evaluation","/api/evaluate",{"model_id":model["id"]})
        cnn=next(m for m in models if m["family"]=="cnn")
        for method in ["gradcam","gradcam++","integrated_gradients","occlusion"]:
            check(method+" real attribution","/api/explain",{"model_id":cnn["id"],"sample_id":sample["sample_id"],"method":method})
        linear=next(m for m in models if m["name"]=="Logistic Regression")
        check("SHAP attribution","/api/explain",{"model_id":linear["id"],"sample_id":"tabular","tabular_index":row["id"],"method":"shap"})
        for path in [sample["image_url"],sample["mask_url"]]:
            r=client.get(path);assert r.status_code==200 and r.headers["content-type"]=="image/png"
        check("permutation attribution","/api/explain",{"model_id":linear["id"],"sample_id":"tabular","method":"permutation"})
    receipt={"created_at":datetime.now(timezone.utc).isoformat(),"checks":checks,"scope":"Actual saved public research artifacts; no private inputs, no clinical validation"}
    (ROOT/"docs/integration-results.json").write_text(json.dumps(receipt,indent=2))
    print(f"{len(checks)} real-artifact integration checks passed")
    return receipt
if __name__=="__main__":run()

