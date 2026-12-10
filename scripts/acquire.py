import argparse
from datasets.wisconsin import acquire
from datasets.acquisition import acquire_busi
from datasets.adapters import import_index
from datasets.registry import write_manifest

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("--per-class",type=int,default=24);p.add_argument("--index")
    a=p.parse_args()
    if a.dataset=="wisconsin":print(acquire())
    elif a.dataset=="busi":print(acquire_busi(a.per_class))
    elif a.index:print(import_index(a.dataset,a.index))
    else:write_manifest();p.error("This dataset requires official acquisition and a canonical --index; see docs/DATASETS.md")

