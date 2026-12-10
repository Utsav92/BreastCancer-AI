import numpy as np
import pytest
from datasets.structured import StructuredDataset
from preprocessing.clinical import ClinicalTransform
from preprocessing.medical import extract_roi,load_nifti
from PIL import Image

def test_nifti_fusion_and_source_pairing(tmp_path):
    import nibabel as nib
    volume=np.random.default_rng(42).random((16,24,8)).astype("float32")
    path=tmp_path/"synthetic.nii.gz"
    nib.save(nib.Nifti1Image(volume,np.diag([1.,2.,3.,1.])),path)
    values,metadata=load_nifti(path)
    assert values.shape==(16,24,8) and metadata["spacing"]==[1.,2.,3.]
    row={"path":str(path),"patient_id":"SYNTHETIC-TEST-ONLY","imaging_patient_id":"SYNTHETIC-TEST-ONLY","clinical_patient_id":"SYNTHETIC-TEST-ONLY","clinical_numeric":{"age":40},"label":0,"roi_slice":4}
    transform=ClinicalTransform().fit([row])
    x,y=StructuredDataset([row],"fusion",32,transform)[0]
    assert x["image"].shape==(1,32,32) and x["present"].tolist()==[True,True]
    row["clinical_patient_id"]="UNRELATED-SYNTHETIC-TEST"
    with pytest.raises(ValueError,match="same patient"):StructuredDataset([row],"fusion",32,transform)[0]
    row.update(path="",clinical_patient_id="SYNTHETIC-TEST-ONLY")
    x,y=StructuredDataset([row],"fusion",32,transform)[0]
    assert x["present"].tolist()==[False,True] and x["image"].sum()==0

def test_roi_geometry():
    im=Image.new("L",(100,80));mask=Image.new("L",im.size)
    roi,seg,box=extract_roi(im,[20,10,50,40],mask,margin=5)
    assert roi.size==seg.size==(40,40) and box==(15,5,55,45)
    with pytest.raises(ValueError):extract_roi(im,[-1,0,50,40])

def test_binary_mc_dropout_probabilities():
    import torch
    from evaluation.calibration import mc_dropout
    model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.5),torch.nn.Linear(4,1))
    mean,std=mc_dropout(model,torch.ones(5,3),passes=4)
    assert mean.shape==(5,2) and torch.allclose(mean.sum(1),torch.ones(5))
    assert std.shape==(5,2)

