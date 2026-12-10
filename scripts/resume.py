"""Resume the exact saved configuration and epoch-boundary state on the same dataset."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from datasets.imaging import ImageDataset
from datasets.registry import ROOT
from training.experiments import make_model
from training.engine import train

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint");p.add_argument("--dataset",required=True);p.add_argument("--architecture",choices=["cnn","vit","unet"],required=True);a=p.parse_args()
    path=Path(a.checkpoint);saved=torch.load(path,map_location="cpu",weights_only=True);config=saved["config"]
    records=json.loads((ROOT/f"data/processed/{a.dataset}/index.json").read_text());by_id={r["sample_id"]:r for r in records}
    splits=json.loads((path.parent/"splits.json").read_text())
    ds={k:ImageDataset([by_id[i] for i in ids],config.get("size",224),saved["task"],k=="train") for k,ids in splits.items()}
    loaders={k:DataLoader(d,batch_size=config.get("batch_size",8),shuffle=k=="train") for k,d in ds.items()}
    model=make_model(a.architecture,len({r["label"] for r in records}),config.get("size",224))
    print(train(model,loaders["train"],loaders["val"],path.parent,config,saved["task"],resume=path))

