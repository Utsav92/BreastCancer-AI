import numpy as np
import pytest
from PIL import Image
from datasets.wisconsin import load
from datasets.adapters import parse_breakhis
from preprocessing.splits import split_records
from preprocessing.quality import audit
from preprocessing.medical import letterbox,transform_boxes,read_dicom,resample_volume

def test_wisconsin():
    x,y,s,n=load()
    assert x.shape==(569,30) and sum(y)==212
    assert len(set(s["train"])&set(s["test"]))==0
    assert sum(map(len,s.values()))==569

def test_group_split_and_leakage():
    records=[{"label":i%2,"patient_id":str(i//2),"sha256":str(i)} for i in range(140)]
    s=split_records(records)
    patients={k:{records[i]["patient_id"] for i in v} for k,v in s.items()}
    assert not patients["train"]&patients["test"]
    bad=[{"label":0,"patient_id":"same","split":"train"},{"label":0,"patient_id":"same","split":"test"},{"label":0,"patient_id":"other","split":"val"}]
    with pytest.raises(ValueError,match="leakage"):split_records(bad)

def test_patient_parse():
    assert parse_breakhis("SOB_B_TA-14-4659-40-001.png")["patient_id"]=="14-4659"
    with pytest.raises(ValueError):parse_breakhis("unknown.png")

def test_duplicates_and_alignment(tmp_path):
    a=np.zeros((50,100),dtype=np.uint8);a[10:30,20:60]=255
    im=Image.fromarray(a);im.save(tmp_path/"a.png");im.save(tmp_path/"b.png")
    records=[{"sample_id":str(i),"path":str(tmp_path/f),"label":0,"patient_id":""} for i,f in enumerate(["a.png","b.png"])]
    quality=audit(records)
    assert quality["duplicates"]==[[0,1]] and records[0]["duplicate_cluster"]==records[1]["duplicate_cluster"]
    assert quality["patient_independence"]=="cannot be guaranteed"
    resized=np.array(letterbox(im,100,mask=True))
    assert resized[35:55,20:60].all()
    assert np.allclose(transform_boxes([[20,10,60,30]],(100,50),100),[[20,35,60,55]])

def test_dicom(tmp_path):
    from pydicom.dataset import FileDataset,FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian,generate_uid
    meta=FileMetaDataset();meta.TransferSyntaxUID=ExplicitVRLittleEndian;meta.MediaStorageSOPClassUID=generate_uid();meta.MediaStorageSOPInstanceUID=generate_uid();meta.ImplementationClassUID=generate_uid()
    ds=FileDataset(str(tmp_path/"test.dcm"),{},file_meta=meta,preamble=b"\0"*128)
    ds.Rows=8;ds.Columns=8;ds.SamplesPerPixel=1;ds.PhotometricInterpretation="MONOCHROME1";ds.BitsAllocated=16;ds.BitsStored=16;ds.HighBit=15;ds.PixelRepresentation=0;ds.RescaleSlope=2;ds.RescaleIntercept=-10
    ds.PixelData=np.arange(64,dtype=np.uint16).tobytes();ds.save_as(tmp_path/"test.dcm",enforce_file_format=True)
    pixels,metadata=read_dicom(tmp_path/"test.dcm")
    assert pixels[0,0]>pixels[-1,-1] and metadata["spacing"] is None
    from preprocessing.medical import read_image
    Image.fromarray(np.arange(256,dtype=np.uint16).reshape(16,16)*200).save(tmp_path/"high-bit.tiff")
    raster=np.asarray(read_image(tmp_path/"high-bit.tiff"))
    assert len(np.unique(raster))>200 and raster[0,0]<raster[8,8]<raster[-1,-1]

def test_resample_memory_budget():
    with pytest.raises(ValueError):resample_volume(np.zeros((16,16,16)),(10,10,10),(.1,.1,.1),max_voxels=10000)

