import numpy as np
import torch
from torch.utils.data import Dataset
from datasets.registry import ROOT
from preprocessing.medical import load_nifti,read_image,letterbox,normalize

class StructuredDataset(Dataset):
    def __init__(self,records,architecture,size=224,clinical_transform=None):
        self.records,self.architecture,self.size,self.clinical=records,architecture,size,clinical_transform
    def __len__(self):return len(self.records)
    def image(self,path,roi_slice=None):
        if str(path).endswith((".nii",".nii.gz",".npy")):
            from PIL import Image
            volume=normalize(np.load(ROOT/path,mmap_mode="r")) if str(path).endswith(".npy") else load_nifti(ROOT/path)[0]
            z=volume.shape[2]//2 if roi_slice is None else int(roi_slice)
            if not 0<=z<volume.shape[2]:raise ValueError("Annotated ROI slice outside source volume")
            im=Image.fromarray((volume[:,:,z]*255).astype("uint8"))
            return torch.tensor(np.array(letterbox(im,self.size),dtype=np.float32)[None]/255)
        return torch.tensor(np.array(letterbox(read_image(ROOT/path),self.size),dtype=np.float32)[None]/255)
    def __getitem__(self,i):
        r=self.records[i];arch=self.architecture
        if arch=="multiview":
            paths=r["views"]
            slots=["L_CC","R_CC","L_MLO","R_MLO"]
            present=torch.tensor([bool(paths.get(s)) for s in slots])
            x={"x":torch.stack([self.image(paths[s]) if paths.get(s) else torch.zeros(1,self.size,self.size) for s in slots]),"present":present}
            labels=torch.tensor(r["breast_labels"],dtype=torch.long)
            for side in [0,1]:
                if not present[side::2].any():labels[side]=-1
            return x,labels
        if arch=="fusion":
            has_image=bool(r.get("path"));has_clinical=bool(r.get("clinical_numeric") or r.get("clinical_categorical"))
            if (has_image and r.get("imaging_patient_id")!=r["patient_id"]) or (has_clinical and r.get("clinical_patient_id")!=r["patient_id"]):
                raise ValueError("Imaging and clinical source identifiers must match the same patient")
            numeric,cat=self.clinical.transform(r)
            x={"image":self.image(r["path"],r.get("roi_slice")) if has_image else torch.zeros(1,self.size,self.size),"numerical":torch.tensor(numeric),"categorical":torch.tensor(cat),"present":torch.tensor([has_image,has_clinical])}
        else:
            path=ROOT/r["path"]
            if path.suffix==".npy":v=normalize(np.load(path,mmap_mode="r"))
            else:v,_=load_nifti(path)
            # NIfTI canonical RAS array axes x,y,z; derive axial slices explicitly.
            v=np.moveaxis(v,2,0)
            center=r.get("roi_slice",v.shape[0]//2)
            count=16 if arch=="mri3d" else 5
            idx=np.clip(np.arange(center-count//2,center+(count+1)//2),0,len(v)-1)
            from PIL import Image
            slices=torch.stack([torch.tensor(np.array(letterbox(Image.fromarray((v[j]*255).astype("uint8")),self.size),dtype=np.float32)[None]/255) for j in idx])
            x=slices.transpose(0,1) if arch=="mri3d" else slices
        return x,torch.tensor(r["label"],dtype=torch.long)

