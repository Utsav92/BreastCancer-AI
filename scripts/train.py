import argparse
import yaml
from training.experiments import classical,tabular,imaging

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",default="wisconsin");p.add_argument("--architecture",default="classical");p.add_argument("--config",default="configs/default.yaml");p.add_argument("--epochs",type=int);p.add_argument("--search-iterations",type=int,default=3)
    a=p.parse_args();config=yaml.safe_load(open(a.config))
    if a.epochs:config["epochs"]=a.epochs
    if a.architecture=="classical":print(classical(a.search_iterations))
    elif a.architecture=="mlp":print(tabular(config))
    else:print(imaging(a.dataset,a.architecture,config))

