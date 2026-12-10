import json
import torch
from torch.utils.data import DataLoader,TensorDataset
from fastapi.testclient import TestClient
from backend.app import app
from training.device import get_device,seed_everything
from training.engine import train

def test_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.backends.mps,"is_available",lambda:False)
    assert str(get_device("mps"))=="cpu"

def test_checkpoint_and_overfit(tmp_path):
    seed_everything(42)
    x=torch.randn(16,4);y=(x[:,0]>0).long()
    model=torch.nn.Linear(4,2)
    loader=DataLoader(TensorDataset(x,y),batch_size=8,shuffle=False)
    config={"epochs":30,"lr":.05,"device":"cpu","patience":30,"gradient_accumulation":3}
    result=train(model,loader,loader,tmp_path,config)
    assert result["history"][-1]["train_loss"]<result["history"][0]["train_loss"]*.4
    checkpoint=torch.load(tmp_path/"best.pt",weights_only=True)
    assert "optimizer" in checkpoint and "scheduler" in checkpoint
    again=train(model,loader,loader,tmp_path,config,resume=tmp_path/"last.pt")
    assert len(again["history"])==len(result["history"])

def test_api_validation_and_no_fabricated_results():
    with TestClient(app) as client:
        assert client.get("/api/health").json()["research_use"].startswith("FOR RESEARCH")
        assert client.post("/api/predict/tabular",json={"model_id":"missing","values":[1]*29}).status_code==422
        assert client.post("/api/predict/tabular",json={"model_id":"missing","values":[1]*30}).status_code==409
        assert client.post("/api/segment",json={"model_id":"missing","sample_id":"fake"}).status_code==409
        assert client.post("/api/predict/ultrasound",files={"file":("test.exe",b"MZ")}).status_code==422
        assert client.get("/api/health",headers={"Host":"evil.example"}).status_code==403

