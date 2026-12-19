"""Exercise fixed decoding with real base weights on FreeSolv followed by ESOL."""
import csv
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer
from model import get_model
from dataloaders import MoleculeDatasetSplitLabel,graph_text_collator_dict,add_prompt_transform_dict
from .metrics import predict_text, regression_row, score

def main():
    import json
    tok = AutoTokenizer.from_pretrained('t5-small')
    net = get_model(SimpleNamespace(few_shot_fashion='linear',transformer_backbone='gimlet',
                    model_name_or_path='haitengzhao/gimlet'),None,tok).eval().cuda()
    collate = graph_text_collator_dict['gimlet'](tokenizer=tok,transform_in_collator=True,rich_features=False)
    for ds, col in [('freesolv','expt'),('esol','measured log solubility in mols per litre')]:
        root=Path(os.environ['DATA_ROOT'])
        data = MoleculeDatasetSplitLabel(str(root),ds,single_split=0)
        prompts=json.loads(Path('prompts/selected_prompt_downstream_task.json').read_text())
        prompt=tok(prompts[ds]['0'][0])
        x=collate([add_prompt_transform_dict['gimlet'](data[i],data[i].y,prompt.input_ids,prompt.attention_mask,
                    {},True,tokenizer=tok,generaltive_label=True) for i in range(2)])
        x={k:v.cuda() for k,v in x.items()}
        with torch.no_grad():
            first=predict_text(net,tok,x)
            x['labels']=torch.ones(2,39,device='cuda',dtype=torch.long)
            x['decoder_input_ids']=x['labels']
            assert first==predict_text(net,tok,x)
            assert first==predict_text(net,tok,{k:x[k] for k in ('graph','input_ids','attention_mask')})
        with next((root/ds/'raw').glob('*.csv')).open() as f:
            truth=[float(r[col]) for r in csv.DictReader(f)][:2]
        print(ds,dict(raw=first,truth=truth,label_invariance=True))
        metrics=score([regression_row(i,str(y+5),y,0) for i,y in enumerate(truth)],True)
        assert metrics['rmse']==metrics['mae']==5 and metrics['residual_sd']==0
        assert score([regression_row(0,'bad',2.,1.)],True)['failure_rate']==1
if __name__=='__main__':
    main()
