import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from datasets.registry import ROOT
from preprocessing.medical import read_image, letterbox, transform_boxes

class ImageDataset(Dataset):
    def __init__(self, records, size=224, task="classification", augment=False, channels=1):
        self.records, self.size, self.task, self.augment, self.channels = records,size,task,augment,channels

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        row = self.records[index]
        im = read_image(ROOT / row["path"], self.channels)
        original_size = im.size
        mask = None
        if self.task == "segmentation":
            if not row.get("mask"):
                raise ValueError("Segmentation requires an actual reference mask, including explicit empty masks")
            mask = read_image(ROOT / row["mask"])
            if mask.size != im.size:
                raise ValueError("Image and mask geometry differ")
        boxes = transform_boxes(row.get("boxes",[]),original_size,self.size)
        im = letterbox(im,self.size)
        if mask is not None:
            mask = letterbox(mask,self.size,mask=True)
        if self.augment and torch.rand(()) < .5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if mask is not None:
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            boxes[:,[0,2]] = self.size-boxes[:,[2,0]]
        x = np.asarray(im,dtype=np.float32)/255
        x = torch.from_numpy(x[None] if x.ndim==2 else x.transpose(2,0,1)).clone()
        if self.task == "segmentation":
            return x,torch.from_numpy((np.asarray(mask)>127).astype(np.float32)[None].copy())
        if self.task == "detection":
            if "boxes" not in row or "box_labels" not in row:
                raise ValueError("Detection requires valid source boxes and class labels")
            return x,{"boxes":torch.tensor(boxes/self.size),"labels":torch.tensor(row["box_labels"],dtype=torch.long)}
        return x,torch.tensor(row["label"],dtype=torch.long)

