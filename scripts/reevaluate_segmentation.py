"""Add transparent foreground/empty-mask breakdowns to an existing fixed test evaluation."""
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from datasets.registry import ROOT
from datasets.imaging import ImageDataset
from inference.service import model_records,load_model
from evaluation.metrics import segmentation_metrics

if __name__=="__main__":
    for m in model_records():
        if m["task"]!="segmentation":continue
        p=ROOT/"experiments"/m["run_id"]
        rows=json.loads((ROOT/f"data/processed/{m['dataset']}/index.json").read_text());lookup={r["sample_id"]:r for r in rows}
        ids=json.loads((p/"splits.json").read_text())["test"]
        loader=DataLoader(ImageDataset([lookup[i] for i in ids],m["size"],"segmentation"),batch_size=4)
        model=load_model(m["id"]);scores=[]
        with torch.no_grad():
            for x,y in loader:
                pred=model(x).sigmoid().numpy()>=.5
                scores += [segmentation_metrics(a[0],b[0].numpy()) for a,b in zip(pred,y)]
        foreground=[s for s in scores if s["pixel_sensitivity"] is not None];empty=[s for s in scores if s["pixel_sensitivity"] is None]
        result=json.loads((p/"result.json").read_text())
        result["models"][0]["metrics"].update(foreground_cases=len(foreground),empty_reference_cases=len(empty),foreground_dice=float(np.mean([s["dice"] for s in foreground])) if foreground else None,empty_mask_dice=float(np.mean([s["dice"] for s in empty])) if empty else None)
        result["evaluation_note"]="Added foreground/empty mask breakdown using the original frozen test split and unchanged weights/threshold. No selection or tuning."
        (p/"result.json").write_text(json.dumps(result,indent=2));print(result["models"][0]["metrics"])

