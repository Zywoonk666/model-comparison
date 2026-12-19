"""Use the pretrained model's token-mean loss with complete within-epoch updates."""
import torch

def train_epoch(model, batches, optimizer, accumulation, audit=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = tokens = step_tokens = step_examples = 0
    updates = []
    for step, batch in enumerate(batches,1):
        labels = batch['labels']
        count = int(labels.ne(-100).sum())
        if not count:
            raise ValueError('all labels ignored in a training microbatch')
        loss = model(**batch,use_cache=False).loss
        if not torch.isfinite(loss):
            raise FloatingPointError('training loss')
        (loss * count).backward()
        loss_sum += loss.detach().item() * count
        tokens += count
        step_tokens += count
        step_examples += len(labels)
        if step % accumulation == 0 or step == len(batches):
            params=[p for g in optimizer.param_groups for p in g['params'] if p.grad is not None]
            torch._foreach_div_([p.grad for p in params],step_tokens)
            norm = torch.stack(torch._foreach_norm([p.grad for p in params])).norm()
            if not torch.isfinite(norm):
                raise FloatingPointError('gradient norm')
            if audit is not None:
                audit(model)
            optimizer.step()
            updates.append((step_examples,step_tokens))
            optimizer.zero_grad(set_to_none=True)
            step_tokens = step_examples = 0
    return loss_sum/tokens, updates
