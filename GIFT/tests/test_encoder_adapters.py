from types import SimpleNamespace

import torch


def test_encoder_adapters_placement_training_generation_and_reload(tiny_gift, gift, gift_batch, tmp_path):
    model = tiny_gift.eval()
    batch = gift_batch()
    inputs = {k: v for k, v in batch.items() if k != 'labels'}
    with torch.no_grad():
        original = model(**batch).logits
        generated = model.generate(**inputs, max_length=4)

    model.add_encoder_adapters(bottleneck_dim=4)
    adapters = model.encoder.adapters
    assert len(adapters) == len(model.encoder.block)
    assert all(adapter.down.out_features == 4 for adapter in adapters)
    assert len({p.data_ptr() for adapter in adapters for p in adapter.parameters()}) == sum(
        len(list(adapter.parameters())) for adapter in adapters)
    assert model.lm_head.weight is not model.decoder.embed_tokens.weight
    assert torch.equal(model.lm_head.weight, model.decoder.embed_tokens.weight)
    with torch.no_grad():
        assert torch.equal(original, model(**batch).logits)
        block_outputs, adapter_inputs = [], []
        hooks = [block.register_forward_hook(lambda _, args, out: block_outputs.append(out[0]))
                 for block in model.encoder.block]
        hooks += [adapter.register_forward_pre_hook(lambda _, args: adapter_inputs.append(args[0]))
                  for adapter in adapters]
        assert torch.equal(generated, model.generate(**inputs, max_length=4))
        for hook in hooks:
            hook.remove()
        assert len(block_outputs) == len(adapter_inputs) == len(adapters)
        assert all(x is y for x, y in zip(block_outputs, adapter_inputs))
        assert all(x.shape[1] == batch['input_ids'].shape[1] + batch['graph'].x.shape[1] + 1
                   for x in adapter_inputs)

    decoder_before = {k: p.detach().clone() for k, p in model.decoder.named_parameters()}
    model.train()
    optimizer = torch.optim.Adam(list(adapters.parameters()) + list(model.lm_head.parameters()), lr=1e-3)
    for step in range(2):
        model.zero_grad()
        model(**batch).loss.backward()
        assert all(adapter.up.weight.grad.abs().sum() > 0 for adapter in adapters)
        if step == 1:
            assert all(adapter.down.weight.grad.abs().sum() > 0 for adapter in adapters)
        assert model.lm_head.weight.grad.abs().sum() > 0
        optimizer.step()
    for key, param in model.decoder.named_parameters():
        assert not param.requires_grad and param.grad is None
        assert torch.equal(param, decoder_before[key])

    model.eval()
    with torch.no_grad():
        out = model(**batch, output_hidden_states=True)
        assert torch.equal(out.logits, model.lm_head(out.decoder_hidden_states[-1] * model.model_dim**-0.5))
        assert not torch.equal(out.logits, original)

    model.save_pretrained(tmp_path)
    args = SimpleNamespace(model_name_or_path=str(tmp_path), transformer_backbone='gimlet',
                           few_shot_fashion='adapter')
    restored = gift.get_model(args, gift.GIMLETConfig(), list(range(model.config.vocab_size))).eval()
    assert restored.config.encoder_adapter_dim == 4
    assert len(restored.encoder.adapters) == len(adapters)
    assert not any(p.requires_grad for p in restored.decoder.parameters())
    with torch.no_grad():
        assert torch.equal(out.logits, restored(**batch).logits)
