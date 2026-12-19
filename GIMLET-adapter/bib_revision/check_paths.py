"""Inspect masks in the real blocks and logits from the actual tied decoder."""
import json
import torch
from transformers import AutoTokenizer
from dataloaders import MoleculeDatasetSplitLabel, graph_text_collator_dict, add_prompt_transform_dict
from .tasks import DATA,ROOT
from .variants import DEFAULT_T,make_model,gradient_inventory

def main():
    tok=AutoTokenizer.from_pretrained('t5-small')
    ps=tok('Predict hydration free energy.')
    ds=MoleculeDatasetSplitLabel(str(DATA),'freesolv',single_split=0)
    collate=graph_text_collator_dict['gimlet'](tokenizer=tok,transform_in_collator=True,rich_features=False)
    batch={k:v.cuda() for k,v in collate([add_prompt_transform_dict['gimlet'](ds[i],ds[i].y,ps.input_ids,
        ps.attention_mask,{},True,tokenizer=tok,generaltive_label=True) for i in (0,1)]).items()}
    report={}
    for arm,first in DEFAULT_T.items():
        net,opt=make_model(arm,first,tok,5,'cuda')
        masks=[]; hooks=[]
        g=batch['graph'].x.size(1)+1
        def record(module,args,kwargs):
            b=kwargs['position_bias'][0,0]
            masks.append(dict(graph_reads_text=bool(b[0,g].isfinite()),text_reads_graph=bool(b[g,0].isfinite())))
        for block in net.encoder.block:
            hooks.append(block.register_forward_pre_hook(record,with_kwargs=True))
        net.train()
        # Actual attention probability dropout calls, including T5 functional dropout.
        import torch.nn.functional as fn
        from unittest.mock import patch
        probability=[]; original=fn.dropout
        def traced(x,p=0.5,training=True,inplace=False):
            if x.ndim==4 and x.shape[-1]==x.shape[-2] and x.shape[-1]==g+len(ps.input_ids):
                probability.append(p if training else 0.)
            return original(x,p,training,inplace)
        with patch.object(fn,'dropout',traced):
            loss=net(**batch).loss
        loss.backward()
        inventory=gradient_inventory(net)
        assert [m['graph_reads_text'] for m in masks]==[i>=first for i in range(1,7)]
        assert all(m['text_reads_graph'] for m in masks) and probability==[0.1]*6
        for hook in hooks: hook.remove()
        net.eval()
        with torch.no_grad():
            def outputs(opened):
                net.encoder.open_layers=opened
                out=net(**batch)
                return out.encoder_last_hidden_state,out.logits
            errors=[]
            for a,b in [([6],[]),([5],[5,6])]:
                x=outputs(a); y=outputs(b)
                errors.append([float((u-v).abs().max()) for u,v in zip(x,y)])
            assert max(max(pair) for pair in errors)<1e-5
            if arm=='B':
                base=outputs([5])[1].clone()
            if arm=='E':
                torch.testing.assert_close(outputs([5])[1],base,atol=2e-5,rtol=2e-5)
        if arm in 'DE':
            for name,p in net.encoder.block[-1].named_parameters():
                if name.startswith(('attention.q_graph','ffn.graph_ffn')):
                    assert p.grad is None or not p.grad.any()
                if name.startswith(('attention.k_graph','attention.v_graph')):
                    assert p.grad is not None and p.grad.any()
        report[arm]=dict(total=sum(p.numel() for p in net.parameters()),params=inventory,
             trainable=sum(r['size'] for r in inventory.values()), nonzero_elements=sum(r['nonzero'] for r in inventory.values()),
             active_tensors_numel=sum(r['size'] for r in inventory.values() if r['nonzero']),
             prob_dropout=probability,residual_dropout=net.config.dropout_rate,ffn_dropout=net.config.dropout_rate,
             masks=masks, max_abs_hidden_logits=errors)
        print(arm,report[arm]['trainable'],errors,flush=True)
        del net,opt
    assert report['E']['trainable']==report['F']['trainable']
    (ROOT/'results/pilot/paths.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    main()
