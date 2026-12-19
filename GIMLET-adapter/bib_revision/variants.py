"""A–G on the same graph encoder and tied decoder head."""
from types import SimpleNamespace
import torch
from torch import nn
from model import get_model
from model.GIMLET.adapter import configure_adapter_training

DEFAULT_T = dict(A=7,B=7,C=5,D=7,E=5,F=5,G=7)
class LowRank(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base=base
        self.down=nn.Linear(base.in_features,rank,bias=False)
        self.up=nn.Linear(rank,base.out_features,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        return self.base(x)+self.up(self.down(x))

def make_model(arm, first, tokenizer, seed, device):
    if first not in range(1,8):
        raise ValueError('first open layer must be 1 to 7')
    torch.manual_seed(seed)
    args=SimpleNamespace(few_shot_fashion='adapter' if arm in 'BCDEF' else 'linear',
            adapter_dim=64, transformer_backbone='gimlet',model_name_or_path='haitengzhao/gimlet',
            use_graph_expert=arm in 'DE')
    model=get_model(args,None,tokenizer)
    model.encoder.open_layers=list(range(first,7))
    model.config.open_layers=model.encoder.open_layers
    if model.encoder.adapters:
        main=configure_adapter_training(model)
    else:
        model.requires_grad_(False)
        model.lm_head.requires_grad_(True)
        main=list(model.lm_head.parameters())
    slow=[]
    for block in model.encoder.block:
        if arm in 'DE':
            modules=[block.attention.q_graph,block.attention.k_graph,block.attention.v_graph,block.ffn.graph_ffn]
        elif arm=='F':
            attn=block.layer[0].SelfAttention
            modules=[attn.q,attn.k,attn.v,block.layer[1].DenseReluDense]
        elif arm=='G':
            attn=block.layer[0].SelfAttention
            attn.q=LowRank(attn.q)
            attn.v=LowRank(attn.v)
            modules=[attn.q.up,attn.q.down,attn.v.up,attn.v.down]
        else:
            modules=[]
        for module in modules:
            module.requires_grad_(True)
            slow.extend(module.parameters())
    assert model.shared.weight is model.lm_head.weight
    model.to(device)
    groups=[dict(params=main,lr=0.01)]
    if slow:
        groups.append(dict(params=slow,lr=0.0001))
    return model,torch.optim.Adam(groups,lr=0.01)

def gradient_inventory(model):
    return {n:dict(size=p.numel(),nonzero=int(torch.count_nonzero(p.grad)) if p.grad is not None else 0)
            for n,p in model.named_parameters() if p.requires_grad}
