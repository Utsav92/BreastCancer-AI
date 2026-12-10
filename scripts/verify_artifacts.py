import json
from datetime import datetime,timezone
from datasets.registry import ROOT,sha256,registry
from inference.service import model_records,experiments,predict_tabular
from datasets.wisconsin import load

def run():
    models=model_records();ids=[m["id"] for m in models]
    assert len(ids)==len(set(ids)),"Duplicate registered model IDs"
    for m in models:
        path=ROOT/m["path"]
        assert path.is_file() and path.stat().st_size>0,m["id"]
        assert "\\" not in m["path"],"Artifact path is not portable"
    samples=0;mask_count=0
    for index in (ROOT/"data/processed").glob("*/index.json"):
        rows=json.loads(index.read_text());receipt=json.loads((index.parent/"acquisition.json").read_text())
        assert sha256(index)==receipt["checksum"],"Index checksum mismatch"
        for row in rows:
            if not row.get("path"):continue
            assert sha256(ROOT/row["path"])==row["sha256"],row["sample_id"]
            if row.get("mask") and row.get("mask_sha256"):
                assert sha256(ROOT/row["mask"])==row["mask_sha256"],row["sample_id"]+" reference mask"
                mask_count+=1
            assert "\\" not in row["path"],"Sample path is not portable"
            samples+=1
    source=next(m for m in models if m["family"]=="mlp")
    x,_,split,_=load();output=predict_tabular(source["id"],x[split["test"][0]].tolist())
    assert 0<=output["calibrated_score"]<=1
    checkpoints=[r["checkpoint"] for r in experiments() if r.get("checkpoint")]
    for path in checkpoints:assert (ROOT/path).is_file()
    result={"created_at":datetime.now(timezone.utc).isoformat(),"status":"passed","registered_models":len(models),"representation_checkpoints":len(checkpoints),"verified_public_image_checksums":samples,"verified_reference_mask_checksums":mask_count,"portable_paths":True,"latest_mlp_inference":"passed","datasets":[{"id":d["id"],"actual_samples":d["actual_samples"],"status":d["status"]} for d in registry()]}
    (ROOT/"docs/artifact-verification.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":run()

