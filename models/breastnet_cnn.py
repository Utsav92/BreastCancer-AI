from torch import nn
from models.blocks import Encoder

class BreastNetCNN(nn.Module):
    def __init__(self,channels=1,classes=2):
        super().__init__()
        self.encoder=Encoder(channels)
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(256,classes))
    def forward(self,x): return self.head(self.encoder(x))

def pretrained_baseline(name,classes=2,pretrained=False):
    """Weights download only when explicitly requested; baselines take RGB images."""
    import torchvision.models as tv
    specs={"resnet18":(tv.resnet18,tv.ResNet18_Weights.DEFAULT),"efficientnet_b0":(tv.efficientnet_b0,tv.EfficientNet_B0_Weights.DEFAULT),"mobilenet_v3_small":(tv.mobilenet_v3_small,tv.MobileNet_V3_Small_Weights.DEFAULT)}
    factory,weights=specs[name]
    model=factory(weights=weights if pretrained else None)
    if name=="resnet18": model.fc=nn.Linear(model.fc.in_features,classes)
    else: model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,classes)
    return model

