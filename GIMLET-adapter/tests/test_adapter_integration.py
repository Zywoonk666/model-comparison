"""Exercise real GIMLET/T5 layers using a tiny local checkpoint.

Only unused GIN/KVPLM/MoMu/LLM imports are replaced, because model/__init__.py
eagerly imports those baselines. No GIMLET, GraphEncoder, T5, or Adapter
computation is mocked. No model download or molecule dataset is required.
"""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def gimlet(monkeypatch):
    pytest.importorskip("transformers")
    original_modules = set(sys.modules)

    def unused_baseline(*args, **kwargs):
        raise AssertionError("This test must only execute the GIMLET backbone")

    imports = {
        "model.GIMLET.gnn_model": ["GNN", "GNN_graphpred"],
        "model.KVPLM.kvplm_model": ["prepare_kvplm_model"],
        "model.MoMu.MoMu_Model": ["get_MoMu_model"],
        "model.llm": ["LLM"],
    }
    for name, attributes in imports.items():
        module = ModuleType(name)
        for attribute in attributes:
            setattr(module, attribute, unused_baseline)
        monkeypatch.setitem(sys.modules, name, module)

    try:
        yield importlib.import_module("model")
    finally:
        for name in set(sys.modules) - original_modules:
            if name == "model" or name.startswith("model."):
                sys.modules.pop(name, None)


def test_pretrained_identity_training_and_checkpoint_reload(gimlet, tmp_path, monkeypatch):
    from transformers import BatchEncoding, T5Config
    from model.GIMLET.adapter import configure_adapter_training

    torch.manual_seed(17)
    graph_args = gimlet.GIMLETConfig()
    graph_args.transformer_backbone = "gimlet"
    config = T5Config(
        vocab_size=32, d_model=16, d_kv=8, d_ff=32,
        num_layers=2, num_decoder_layers=2, num_heads=2,
        dropout_rate=0.0, decoder_start_token_id=0, pad_token_id=0,
        eos_token_id=1,
    )
    cls = gimlet.GraphT5TransformerForConditionalGeneration
    baseline = cls(config, graph_args).eval()
    base_path = tmp_path / "base"
    baseline.save_pretrained(base_path)

    args = SimpleNamespace(
        transformer_backbone="gimlet", model_name_or_path="haitengzhao/gimlet",
        tokenizer_name=str(base_path), few_shot_fashion="adapter", adapter_dim=4,
    )
    # Exercise the official-checkpoint branch without network access, using
    # real from_pretrained() loading of the tiny local checkpoint instead.
    load_config = gimlet.AutoConfig.from_pretrained
    load_model = cls.from_pretrained
    with monkeypatch.context() as patch:
        patch.setattr(gimlet.AutoConfig, "from_pretrained", lambda *a, **kw: load_config(base_path))
        patch.setattr(cls, "from_pretrained", lambda *a, **kw: load_model(base_path, **kw))
        adapted = gimlet.get_model(args, graph_args, list(range(32))).eval()

    assert len(adapted.encoder.adapters) == 2
    assert adapted.config.adapter_dim == 4
    for name, tensor in baseline.state_dict().items():
        assert torch.equal(tensor, adapted.state_dict()[name]), name
    for adapter in adapted.encoder.adapters:
        assert torch.count_nonzero(adapter.up.weight).item() == 0
        assert torch.count_nonzero(adapter.up.bias).item() == 0

    graph = BatchEncoding({
        "x": torch.tensor([[[2, 514], [3, 514], [4, 514]]] * 2),
        "in_degree": torch.tensor([[2, 3, 2]] * 2),
        "out_degree": torch.tensor([[2, 3, 2]] * 2),
        "attn_bias": torch.zeros(2, 4, 4),
        "spatial_pos": torch.tensor([[[1, 2, 3], [2, 1, 2], [3, 2, 1]]] * 2),
        "attn_edge_type": torch.ones(2, 3, 3, 2, dtype=torch.long),
        "edge_input": torch.ones(2, 3, 3, 2, 2, dtype=torch.long),
    })
    batch = dict(
        graph=graph,
        input_ids=torch.tensor([[2, 3, 4, 1], [5, 6, 1, 0]]),
        attention_mask=torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
        labels=torch.tensor([[7, 1, -100], [8, 9, 1]]),
    )

    seen_shapes = []
    hooks = [adapter.register_forward_pre_hook(
        lambda module, inputs: seen_shapes.append(tuple(inputs[0].shape))
    ) for adapter in adapted.encoder.adapters]
    with torch.no_grad():
        expected = baseline(**batch).logits
        actual = adapted(**batch).logits
    for hook in hooks:
        hook.remove()
    assert seen_shapes == [(2, 8, 16), (2, 8, 16)]
    assert torch.equal(expected, actual)

    generation_batch = {key: value for key, value in batch.items() if key != "labels"}
    with torch.no_grad():
        assert torch.equal(
            baseline.generate(**generation_batch, max_length=4),
            adapted.generate(**generation_batch, max_length=4),
        )

    params = configure_adapter_training(adapted)
    frozen = {name: p.detach().clone() for name, p in adapted.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.Adam(params, lr=1e-3)
    adapted.train()
    for step in range(2):
        optimizer.zero_grad()
        loss = adapted(**batch).loss
        assert torch.isfinite(loss)
        loss.backward()
        for adapter in adapted.encoder.adapters:
            assert adapter.up.weight.grad.abs().sum().item() > 0
            if step == 1:
                assert adapter.down.weight.grad.abs().sum().item() > 0
        optimizer.step()
    for name, p in adapted.named_parameters():
        if name in frozen:
            assert p.grad is None
            assert torch.equal(p, frozen[name]), name

    adapted.eval()
    saved_path = tmp_path / "adapted"
    adapted.save_pretrained(saved_path)
    restored, info = cls.from_pretrained(saved_path, output_loading_info=True)
    assert info["missing_keys"] == []
    assert info["unexpected_keys"] == []
    assert restored.config.adapter_dim == 4
    with torch.no_grad():
        assert torch.equal(adapted(**batch).logits, restored(**batch).logits)

    # Also exercise the existing local-checkpoint entry point with adapter mode.
    args.model_name_or_path = str(saved_path)
    restored_local = gimlet.get_model(args, graph_args, list(range(32))).eval()
    with torch.no_grad():
        assert torch.equal(adapted(**batch).logits, restored_local(**batch).logits)


def test_gift_switches_layer_masks_and_reload(gimlet, tmp_path, monkeypatch):
    import itertools
    from transformers import BatchEncoding, T5Config

    graph_args = gimlet.GIMLETConfig()
    graph_args.transformer_backbone = "gimlet"
    config = T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=6,
                      num_decoder_layers=1, num_heads=2, dropout_rate=0.,
                      decoder_start_token_id=0, adapter_dim=4)
    cls = gimlet.GraphT5TransformerForConditionalGeneration
    path = tmp_path / "native"
    cls(config, graph_args).save_pretrained(path)
    graph = BatchEncoding(dict(
        x=torch.tensor([[[2, 514], [3, 514], [0, 0]]]),
        in_degree=torch.tensor([[2, 2, 0]]), out_degree=torch.tensor([[2, 2, 0]]),
        attn_bias=torch.zeros(1, 4, 4), spatial_pos=torch.ones(1, 3, 3, dtype=torch.long),
        attn_edge_type=torch.ones(1, 3, 3, 2, dtype=torch.long),
        edge_input=torch.ones(1, 3, 3, 2, 2, dtype=torch.long)))
    graph.attn_bias[:, :, -1] = -torch.inf
    batch = dict(graph=graph, input_ids=torch.tensor([[2, 1, 0]]), attention_mask=torch.tensor([[1, 1, 0]]),
                 labels=torch.tensor([[5, 1]]))
    stack = importlib.import_module("model.GIMLET.GIMLETEncoderStack")
    compute = stack.compute_optimal_transport_plan
    plans = []

    def record_plan(*args, **kwargs):
        plan, costs = compute(*args, **kwargs)
        assert plan[:, -1].count_nonzero() == plan[:, :, -1].count_nonzero() == 0
        plans.append(plan)
        return plan, costs

    monkeypatch.setattr(stack, "compute_optimal_transport_plan", record_plan)
    for ot, gem, progressive in itertools.product((False, True), repeat=3):
        args = SimpleNamespace(transformer_backbone="gimlet", model_name_or_path=str(path),
                               tokenizer_name=str(path), few_shot_fashion="adapter", adapter_dim=4,
                               use_ot_alignment=ot, use_graph_expert=gem, use_progressive_mask=progressive)
        model = gimlet.get_model(args, graph_args, range(32)).eval()
        biases = []
        hooks = [block.register_forward_pre_hook(
            lambda _, inputs, kw: biases.append(kw["position_bias"]), with_kwargs=True)
            for block in model.encoder.block]
        plans.clear()
        with torch.no_grad():
            expected = model(**batch).logits
        for hook in hooks:
            hook.remove()
        assert torch.isfinite(expected).all()
        assert len(plans) == (6 if ot else 0)
        assert len(biases) == len(model.encoder.adapters) == 6
        for layer, bias in enumerate(biases):
            gq_tk = bias[:, :, :3, 4:6]
            assert torch.isneginf(gq_tk).all() if layer < 4 or not progressive else torch.isfinite(gq_tk).all()
            assert torch.isfinite(bias[:, :, 4:6, :3]).all()
            assert (bias[..., -1] < -1e9).all()
            assert (bias[..., 3] < -1e9).all()
        if gem:
            assert all(torch.equal(b.attention.q_graph.weight, b.attention.q_text.weight) for b in model.encoder.block)
        if ot and gem and progressive:
            saved = tmp_path / "all"
            model.save_pretrained(saved)
            restored, info = cls.from_pretrained(saved, output_loading_info=True)
            assert not info["missing_keys"] and not info["unexpected_keys"]
            with torch.no_grad():
                assert torch.equal(expected, restored.eval()(**batch).logits)
