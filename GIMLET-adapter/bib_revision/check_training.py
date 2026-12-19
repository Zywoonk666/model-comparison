import torch
from types import SimpleNamespace
from .training import train_epoch

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w=torch.nn.Parameter(torch.tensor(1.0))
    def forward(self,labels,use_cache=False):
        return SimpleNamespace(loss=(self.w-labels[labels!=-100].float()).square().mean())

net=Toy()
opt=torch.optim.SGD(net.parameters(),lr=0.1)
b=[dict(labels=torch.tensor([[2,-100],[4,6]])),dict(labels=torch.tensor([[8,-100]])),
   dict(labels=torch.tensor([[3,-100]]))]
for _ in range(2):
    before=net.w.item()
    _,steps=train_epoch(net,b,opt,2)
    # First update is mean over [2,4,6,8]; final update has a single target of 3.
    expected=(0.8*before+0.2*5)*0.8+0.2*3
    assert abs(expected-net.w.item())<1e-6 and net.w.grad is None and steps==[(3,4),(1,1)]
print('Unequal token counts, short final batch, two epochs and exact SGD updates passed.')
