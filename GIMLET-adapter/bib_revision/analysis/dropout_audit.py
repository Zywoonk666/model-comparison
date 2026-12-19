"""Record executed dropout modules and verify expert copies on a labeled batch."""
import json
import torch
from transformers import AutoTokenizer
from dataloaders import MoleculeDatasetSplitLabel,graph_text_collator_dict,add_prompt_transform_dict
from ..tasks import ROOT,DATA
from ..variants import make_model

def main():
    tok=AutoTokenizer.from_pretrained('t5-small',local_files_only=True)
    ps=tok('Predict the hydration free energy.')
    ds=MoleculeDatasetSplitLabel(str(DATA),'freesolv',single_split=0)
    batch=graph_text_collator_dict['gimlet'](tokenizer=tok,transform_in_collator=True,rich_features=False)([
        add_prompt_transform_dict['gimlet'](ds[i],ds[i].y,ps.input_ids,ps.attention_mask,{},True,
            tokenizer=tok,generaltive_label=True) for i in (0,1)])
    shared,_=make_model('C',5,tok,5,'cpu')
    expert,_=make_model('E',5,tok,5,'cpu')
    checks=0
    for a,b in zip(shared.encoder.block,expert.encoder.block):
        att=a.layer[0].SelfAttention
        for modal in ('graph','text'):
            for proj in ('q','k','v'):
                assert torch.equal(getattr(att,proj).weight,getattr(b.attention,proj+'_'+modal).weight)
                checks+=1
            ff=getattr(b.ffn,modal+'_ffn')
            for idx,ref in [(0,'wi'),(3,'wo')]:
                assert torch.equal(ff[idx].weight,getattr(a.layer[1].DenseReluDense,ref).weight)
                checks+=1
        assert torch.equal(b.attention.o_proj.weight,att.o.weight)
        checks+=1
    assert all(torch.equal(p,q) for p,q in zip(shared.encoder.adapters.parameters(),expert.encoder.adapters.parameters()))
    report={}
    for arm,net in [('C',shared),('E',expert)]:
        calls={}
        def hook(name):
            def record(m,x,y):
                calls[name]=dict(p=m.p,training=m.training,shape=list(y.shape))
            return record
        for n,m in net.encoder.block.named_modules():
            if isinstance(m,torch.nn.Dropout):
                m.register_forward_hook(hook(n))
        net.train()
        net(**batch).loss.backward()
        for i in range(6):
            names=(['layer.0.dropout','layer.1.dropout','layer.1.DenseReluDense.dropout'] if arm=='C' else
                   ['dropout_1','dropout_2','ffn.graph_ffn.2','ffn.text_ffn.2','attention.probability_dropout'])
            for name in names:
                assert calls[f'{i}.{name}']['p']==0.1 and calls[f'{i}.{name}']['training']
        report[arm]=calls
    report['verified_projection_copies']=checks
    (ROOT/'results/pilot/dropout-and-initialization.json').write_text(json.dumps(report,indent=2))
    print(checks,'exact projection copies, shared adapter initialization and all executed branch dropout rates verified')
if __name__=='__main__':main()
