"""Export twelve public BUSI cases and actual checkpoint outputs for a research demo."""
import json
import shutil
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import cv2
import numpy as np
from PIL import Image
from datasets.registry import ROOT,sha256
from inference.service import model_records,predict_image
from training.device import seed_everything

def run():
    seed_everything(42)
    target=ROOT/"demo-video";assets=target/"assets";assets.mkdir(parents=True,exist_ok=True)
    (assets/"scans").mkdir(exist_ok=True);(assets/"fonts").mkdir(exist_ok=True)
    font=ROOT/"frontend/node_modules/@fontsource-variable/manrope/files/manrope-latin-wght-normal.woff2"
    shutil.copy2(font,assets/"fonts/Manrope.woff2")
    shutil.copy2(font.parent.parent/"LICENSE",assets/"fonts/OFL.txt")
    model=next(m for m in model_records() if m["family"]=="cnn" and m["dataset"]=="busi")
    splits=json.loads((ROOT/"experiments"/model["run_id"]/"splits.json").read_text())
    index=json.loads((ROOT/"data/processed/busi/index.json").read_text());by_id={r["sample_id"]:r for r in index}
    selections={}
    for label in ["normal","benign","malignant"]:
        ids=[i for i in splits["test"] if by_id[i]["class_name"]==label]
        ids += [i for i in splits["val"] if by_id[i]["class_name"]==label]
        selections[label]=ids[:4]
    ids=[selections[label][i] for i in range(4) for label in ["normal","benign","malignant"]]
    cases=[]
    for i,sample_id in enumerate(ids):
        row=by_id[sample_id];response=predict_image(model["id"],sample_id,"classification")
        with Image.open(ROOT/row["path"]) as image:
            width,height=image.size
            image.convert("RGB").save(assets/f"scans/{sample_id}.png")
        mask=np.array(Image.open(ROOT/row["mask"]).convert("L"))>127
        contours,_=cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        paths=[]
        for contour in contours:
            if cv2.contourArea(contour)<16:continue
            points=contour[:,0]
            paths.append("M"+" L".join(f"{int(x)},{int(y)}" for x,y in points)+" Z")
        source_partition="test" if sample_id in splits["test"] else "validation — used for calibration"
        output=response["output"]
        case={"number":i+1,"sample_id":sample_id,"source_label":row["class_name"],"source_label_index":row["label"],"partition":source_partition,"image":f"assets/scans/{sample_id}.png","width":width,"height":height,"reference_paths":paths,"raw_scores":output["raw_scores"],"calibrated_scores":output["calibrated_scores"],"raw_top_class":output["class_names"][int(np.argmax(output["raw_scores"]))],"calibrated_top_class":output["class_names"][output["predicted_class"]],"abstain":output["uncertainty"]["abstain"],"entropy":output["uncertainty"]["entropy"],"model_id":model["id"],"model_version":model["version"],"source_sha256":row["sha256"],"mask_sha256":row["mask_sha256"],"export_sha256":sha256(assets/f"scans/{sample_id}.png")}
        cases.append(case)
        print(f"{i+1:02d} {sample_id}: source={row['class_name']}; raw top={case['raw_top_class']}; abstain={case['abstain']}",flush=True)
    data={"created_at":datetime.now(timezone.utc).isoformat(),"duration":120,"fps":30,"width":1920,"height":1080,"modality":"ultrasound","source":"BUSI public research subset, MedOtter mirror","source_url":"https://huggingface.co/datasets/MedOtter/BUSI","source_paper":"https://doi.org/10.1016/j.dib.2019.104863","license":"CC BY 4.0 as declared by mirror; source citation required","model":{"name":"BreastNet-CNN","id":model["id"],"version":model["version"],"epochs":len(model["history"]),"heldout_balanced_accuracy":model["metrics"]["balanced_accuracy"],"calibration_temperature":model["temperature"],"abstention_threshold":.65},"counts":dict(Counter(c["source_label"] for c in cases)),"abstentions":sum(c["abstain"] for c in cases),"partition_counts":dict(Counter(c["partition"] for c in cases)),"selection":"Four distinct source-annotated scans per category. Test first, then validation to complete category balance. No training images selected; validation was used for calibration. Curated demonstration, not an evaluation cohort.","limitations":["Source labels are separate from model outputs","Weak development model; abstention does not imply a negative finding","Patient identifiers unavailable; patient independence cannot be guaranteed","Public viewer JPEG derivatives; reference contours are annotations, not AI detections","For research and education only; not for clinical diagnosis"],"cases":cases}
    (target/"cases.json").write_text(json.dumps(data,indent=2))
    print(json.dumps({"counts":data["counts"],"abstentions":data["abstentions"],"partition_counts":data["partition_counts"]}))
    return data
if __name__=="__main__":run()

