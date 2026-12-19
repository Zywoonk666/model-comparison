"""Check the local base checkpoint with two real FreeSolv molecules."""
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer
from model import get_model
from model.GIMLET.adapter import configure_adapter_training
from dataloaders import MoleculeDatasetSplitLabel, graph_text_collator_dict, add_prompt_transform_dict

def main():
    torch.manual_seed(5)
    tokenizer = AutoTokenizer.from_pretrained('t5-small',local_files_only=True)
    opt = SimpleNamespace(few_shot_fashion='adapter', adapter_dim=64,transformer_backbone='gimlet',
                          model_name_or_path='haitengzhao/gimlet')
    net = get_model(opt, None, tokenizer).cuda()
    params = configure_adapter_training(net)
    ds = MoleculeDatasetSplitLabel(root=os.environ['DATA_ROOT'],name='freesolv',single_split=0)
    prompt = tokenizer('Predict the experimental hydration free energy.')
    samples = [add_prompt_transform_dict['gimlet'](ds[i], ds[i].y, prompt.input_ids, prompt.attention_mask,
                {}, True, tokenizer=tokenizer, generaltive_label=True) for i in (0,1)]
    batch = graph_text_collator_dict['gimlet'](tokenizer=tokenizer,transform_in_collator=True,rich_features=False)(samples)
    loss = net(**{k:v.cuda() for k,v in batch.items()}).loss
    loss.backward()
    assert torch.isfinite(loss) and net.lm_head.weight.grad.abs().max() > 0
    print(dict(molecules=2, loss=loss.item(), trainable=sum(p.numel() for p in params),
               head_tied=net.lm_head.weight is net.shared.weight, device=torch.cuda.get_device_name()))
if __name__ == '__main__':
    main()
