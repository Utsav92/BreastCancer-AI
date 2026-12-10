import pytest
import torch
from models.tabular_mlp import TabularMLP
from training.experiments import make_model
from evaluation.losses import segmentation_loss,tversky_loss,focal_loss,contrastive_loss
from models.detector import detection_loss
from models.breastfusion_mini import BreastFusionMini
from models.multiview_mammo import MultiViewMammo
from models.breastfm_mini import BreastFMMini

torch.set_num_threads(2)

@pytest.mark.parametrize("architecture",["cnn","unet","vit","detector","pathology","mri25d","mri3d"])
def test_forward_backward(architecture):
    model=make_model(architecture,classes=3,size=64,channels=3 if architecture=="pathology" else 1)
    x=torch.randn(2,3,3,64,64) if architecture=="pathology" else torch.randn(2,1,8,32,32) if architecture=="mri3d" else torch.randn(2,3,1,64,64) if architecture=="mri25d" else torch.randn(2,1,64,64)
    output=model(x)
    if architecture=="detector":
        targets=[{"boxes":torch.tensor([[.2,.2,.6,.6]]),"labels":torch.tensor([1])} for _ in range(2)]
        loss=detection_loss(output,targets)
        with torch.no_grad():assert len(model.predict(x,threshold=.9))==2
    elif architecture=="unet":
        assert output.shape==(2,1,64,64)
        loss=segmentation_loss(output,torch.zeros_like(output))
    else:
        assert output.shape==(2,3)
        loss=output.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

def test_tabular_and_losses():
    assert TabularMLP()(torch.randn(4,30)).shape==(4,1)
    logits=torch.randn(2,1,32,32,requires_grad=True);target=torch.zeros_like(logits)
    assert torch.isfinite(tversky_loss(logits,target))
    assert torch.isfinite(focal_loss(torch.randn(4,3),torch.tensor([0,1,2,1])))
    assert torch.isfinite(contrastive_loss(torch.randn(4,8),torch.randn(4,8)))

@pytest.mark.parametrize("fusion",["gated","concat","cross_attention"])
def test_missing_modality(fusion):
    model=BreastFusionMini(fusion=fusion).eval()
    x=torch.randn(3,1,64,64);n=torch.randn(3,8);c=torch.zeros(3,2,dtype=torch.long)
    present=torch.tensor([[True,False],[False,True],[True,True]])
    out=model(x,n,c,present)
    assert out.shape==(3,2) and torch.isfinite(out).all()
    with pytest.raises(ValueError):model(x,n,c,torch.zeros_like(present))
    n[0]=float("nan");x[1]=float("nan")
    assert torch.isfinite(model(x,n,c,present)).all()

def test_multiview_missing_breast():
    model=MultiViewMammo().eval()
    output=model(torch.randn(2,4,1,64,64),torch.tensor([[True,False,True,False],[False,True,False,True]]))
    assert output.shape==(2,2,5) and torch.isfinite(output).all()
    assert (output[0,1]==0).all()

def test_foundation_tasks():
    model=BreastFMMini().eval()
    inputs={"ultrasound":torch.randn(2,1,64,64)}
    assert model(inputs).shape==(2,3)
    assert model(inputs,task="reconstruction").shape==(2,1,32,32)
    assert model(inputs,task="segmentation").shape==(2,1,64,64)
    assert 5_000_000<sum(p.numel() for p in model.parameters())<20_000_000

