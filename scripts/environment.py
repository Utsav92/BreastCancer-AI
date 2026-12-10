import importlib.metadata
import json
import platform
import sys
from datasets.registry import ROOT
from training.device import get_device
if __name__=="__main__":
    names=["torch","torchvision","numpy","scipy","scikit-learn","pandas","pydicom","nibabel","fastapi","pydantic","pytest","shap","xgboost","lightgbm"]
    packages={}
    for name in names:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]="not installed"
    record={"python":sys.version,"platform":platform.platform(),"architecture":platform.machine(),"device":str(get_device()),"packages":packages,"mps_tested":False}
    (ROOT/"docs/execution-environment.json").write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))

