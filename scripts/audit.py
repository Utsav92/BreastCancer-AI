import argparse
import json
from preprocessing.quality import audit_index
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("index");a=p.parse_args();print(json.dumps(audit_index(a.index),indent=2))

