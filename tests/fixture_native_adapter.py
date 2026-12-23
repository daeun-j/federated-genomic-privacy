"""Small embedding model for native-head defense integration, never biological data."""
import torch
from torch import nn
from torch.nn import functional as F

class FixtureModel(nn.Module):
    def __init__(self):
        super().__init__();self.embedding=nn.Embedding(12,4);self.lm_head=nn.Linear(4,2)
    def forward(self,ids):return self.lm_head(self.embedding(ids).mean(1))

class FixtureAdapter:
    def __init__(self,config,rows):self.model=FixtureModel()
    def ids(self,row):return torch.tensor([[int(row['features'][0])%12,2,3]],device=next(self.model.parameters()).device)
    def loss(self,model,row):return F.cross_entropy(model(self.ids(row)),torch.tensor([int(row['label'])],device=next(model.parameters()).device))
    def encode(self,row):return self.model.embedding(self.ids(row)).mean(1)
    def metadata(self):return {'adapter':'synthetic_embedding_fixture','experimental_status':'smoke_test_only'}
