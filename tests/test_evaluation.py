import numpy as np
import torch
from evaluation.metrics import classification_metrics,segmentation_metrics,bootstrap_ci
from evaluation.calibration import fit_temperature
from evaluation.detection import detection_metrics

def test_perfect_and_empty_metrics():
    r=classification_metrics([0,0,1,1],[.1,.2,.8,.9])
    assert r["roc_auc"]==1 and r["specificity"]==1 and r["sensitivity"]==1
    empty=np.zeros((10,10))
    assert segmentation_metrics(empty,empty)["dice"]==1
    assert segmentation_metrics(np.ones((10,10)),empty)["dice"]==0
    assert bootstrap_ci([0,0,1,1],[.1,.2,.8,.9],iterations=20)["lower"]==1

def test_calibration():
    assert .04<fit_temperature(np.array([[2.,-1.],[-2.,3.],[1.,0.],[0.,1.]]),np.array([0,1,1,0]))<21

def test_detection_perfect():
    p=[{"boxes":[[.1,.1,.5,.5]],"labels":[0],"scores":[.9]}]
    t=[{"boxes":[[.1,.1,.5,.5]],"labels":[0]}]
    r=detection_metrics(p,t)
    assert r["map_50"]==1 and r["lesion_sensitivity"]==1 and r["false_positives_per_image"]==0

