import json
import numpy as np
import pytest
import torch
from PIL import Image
from datasets.imaging import ImageDataset
from datasets.adapters import import_index
from preprocessing.clinical import ClinicalTransform
from models.breastnet_cnn import pretrained_baseline
from training.device import get_device

def test_geometric_flip_alignment(tmp_path,monkeypatch):
    image=np.zeros((32,32),dtype=np.uint8);image[4:14,2:10]=255
    Image.fromarray(image).save(tmp_path/"image.png");Image.fromarray(image).save(tmp_path/"mask.png")
    record={"path":str(tmp_path/"image.png"),"mask":str(tmp_path/"mask.png"),"label":0,"boxes":[[2,4,10,14]],"box_labels":[0]}
    monkeypatch.setattr(torch,"rand",lambda *args,**kwargs:torch.tensor(0.))
    x,y=ImageDataset([record],32,"segmentation",True)[0]
    assert torch.equal(x,y) and x[0,4:14,22:30].sum()==80
    x,target=ImageDataset([record],32,"detection",True)[0]
    assert torch.allclose(target["boxes"],torch.tensor([[22/32,4/32,30/32,14/32]]))

def test_clinical_transform_training_only():
    records=[{"clinical_numeric":{"age":40+i},"clinical_categorical":{"status":"baseline"}} for i in range(3)]
    transform=ClinicalTransform().fit(records)
    mean=transform.scaler.mean_.copy()
    numeric,cat=transform.transform({"clinical_numeric":{"age":1000},"clinical_categorical":{"status":"unseen"}})
    assert cat.tolist()==[0] and np.array_equal(mean,transform.scaler.mean_)

def test_outcome_leakage_and_cbis_aliases(tmp_path,monkeypatch):
    import datasets.adapters as adapters
    monkeypatch.setattr(adapters,"ROOT",tmp_path);monkeypatch.setattr(adapters,"write_manifest",lambda:None)
    (tmp_path/"data").mkdir();Image.new("L",(8,8)).save(tmp_path/"data/image.png")
    record={"sample_id":"source","patient_id":"Calc-Test_P_00038_LEFT_CC","path":"data/image.png","label":0,"task":"pathology_classification","label_provenance":"source"}
    index=tmp_path/"index.json";index.write_text(json.dumps([record]))
    out=import_index("cbis_ddsm",index);assert json.loads(out.read_text())[0]["patient_id"]=="P_00038"
    record.update(patient_id="known-source-patient",prediction_time="2020-01-01T00:00:00Z",feature_times={"age":"2021-01-01T00:00:00Z"},clinical_numeric={"age":50})
    index.write_text(json.dumps([record]))
    with pytest.raises(ValueError,match="Post-prediction"):import_index("ispy2",index)
    record.update(feature_times={"pCR":"2019-01-01T00:00:00Z"},clinical_numeric={"pCR":1})
    index.write_text(json.dumps([record]))
    with pytest.raises(ValueError,match="Outcome"):import_index("ispy2",index)

@pytest.mark.parametrize("name",["resnet18","efficientnet_b0","mobilenet_v3_small"])
def test_optional_baseline_without_download(name):
    model=pretrained_baseline(name,pretrained=False).eval()
    with torch.no_grad():assert model(torch.randn(1,3,64,64)).shape==(1,2)

@pytest.mark.skipif(not torch.backends.mps.is_available(),reason="No Apple MPS device on this host")
def test_actual_mps():
    from models.breastnet_cnn import BreastNetCNN
    model=BreastNetCNN().to(get_device())
    assert torch.isfinite(model(torch.randn(2,1,64,64,device=get_device()))).all()

