from torch import nn

class TabularMLP(nn.Module):
    def __init__(self,features=30,classes=1):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(features,128),nn.BatchNorm1d(128),nn.ReLU(),nn.Dropout(.25),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,classes))
    def forward(self,x): return self.net(x)

