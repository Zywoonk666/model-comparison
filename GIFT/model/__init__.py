from .graphormer.models.graphormer import GraphormerModel
from .Arguments import GIMLETConfig,GraphormerConfig,GinConfig,KVPLMConfig,MoMuConfig,MolT5Config, GalacticaConfig, GPT3Config
from model.GIFT.GIMLETTransformerForConditionalGeneration import GraphT5TransformerForConditionalGeneration
from .graphormer.models.graphormer import base_architecture,graphormer_base_architecture,graphormer_slim_architecture,graphormer_large_architecture
from .graphormer.models.graphormer_multitask import GraphormerModelMultiTask
from .KVPLM.kvplm_model import prepare_kvplm_model
from .llm import LLM
from transformers import OPTForCausalLM
import torch.optim as optim
from model.GIFT.gnn_model import GNN, GNN_graphpred
def get_MoMu_model(*args, **kwargs):
    from .MoMu.MoMu_Model import get_MoMu_model as build_model
    return build_model(*args, **kwargs)


GraphTransformer_dict={'gimlet':GraphT5TransformerForConditionalGeneration,'gint5':GraphT5TransformerForConditionalGeneration,'kvplm':prepare_kvplm_model,'momu':get_MoMu_model, 'galactica':OPTForCausalLM}



from transformers import (
    AutoConfig,
)


def get_model(args,graph_args,tokenizer):
    config = AutoConfig.from_pretrained(args.model_name_or_path)
    adapter_tuning = getattr(args, 'few_shot_fashion', None) == 'adapter'
    adapter_dim = getattr(args, 'adapter_dim', None)
    saved_adapter_dim = getattr(config, 'encoder_adapter_dim', None)
    if adapter_tuning or saved_adapter_dim is not None:
        if args.transformer_backbone != 'gimlet':
            raise ValueError('The GIFT encoder adapters require the gimlet backbone')
        if adapter_dim is not None and saved_adapter_dim not in (None, adapter_dim):
            raise ValueError('adapter_dim differs from the saved encoder adapter width')
    if saved_adapter_dim is not None or hasattr(config, 'decoder_adapter_dim'):
        # A saved GIFT adapter model includes its head, graph experts and their config.
        return GraphT5TransformerForConditionalGeneration.from_pretrained(args.model_name_or_path, config=config)

    graph_dict = vars(graph_args)
    graph_dict['use_projector'] = getattr(args, 'use_projector', True)
    graph_dict['alignment_mode'] = getattr(args, 'alignment_mode', 'sinkhorn')
    graph_dict['use_ot_alignment'] = getattr(args, 'use_ot_alignment', True)
    graph_dict['use_progressive_mask'] = getattr(args, 'use_progressive_mask', True)
    graph_dict['use_graph_expert'] = getattr(args, 'use_graph_expert', True)
    graph_dict['transformer_backbone'] = getattr(args, 'transformer_backbone', 'gimlet')
    graph_dict['projector_act'] = getattr(args, 'projector_act', 'gelu')
    graph_dict['projector_blocks'] = getattr(args, 'projector_blocks', 2)
    graph_dict['projector_dropout'] = getattr(args, 'projector_dropout', 0.1)


    config.graph_args = graph_dict
    if not (args.transformer_backbone in ['kvplm','momu','galactica','gpt3']):
        
        if args.model_name_or_path=='haitengzhao/gimlet':
            model = GraphTransformer_dict[args.transformer_backbone].from_pretrained(
                args.model_name_or_path,
                config=config
            )

        else: #load from local file:
            config_kwargs = {
                "cache_dir": None,
                "revision": 'main',
                "use_auth_token":  None,
            }
            config = AutoConfig.from_pretrained(args.tokenizer_name, **config_kwargs)
            config.vocab_size=len(tokenizer)
            graph_args.transformer_backbone = args.transformer_backbone
            config.graph_args = vars(graph_args)  #use the user-provided graph args

            model = GraphTransformer_dict[args.transformer_backbone].from_pretrained(
                args.model_name_or_path,
                from_tf=bool(".ckpt" in args.model_name_or_path),
                config=config,
                # graph_args=graph_args,
                cache_dir=None,
                revision='main',
                use_auth_token=None,
                ignore_mismatched_sizes=True,
            )
            model.resize_token_embeddings(len(tokenizer))


    elif args.transformer_backbone == 'kvplm':
        model = GraphTransformer_dict[args.transformer_backbone](graph_args)
    elif args.transformer_backbone == 'momu':
        model = GraphTransformer_dict[args.transformer_backbone](graph_args)
    elif args.transformer_backbone == 'galactica':
        model = GraphTransformer_dict[args.transformer_backbone].from_pretrained(
            args.model_name_or_path,
        )
    elif args.transformer_backbone == 'gpt3':
        model = LLM(model=args.model_name_or_path)
    else:
        raise ValueError("not supported model type")
    if (
        getattr(args, 'use_graph_expert', True)
        and hasattr(model, 'encoder')
        and hasattr(model.encoder, 'convert_to_graph_experts')
    ):
        model.encoder.convert_to_graph_experts()

    if adapter_tuning:
        model.add_encoder_adapters(64 if adapter_dim is None else adapter_dim)

    return model


def get_graph_model(args,graph_args):
    if args.backbone == 'graphormer':
        graph_args.num_classes=args.num_tasks
        model = GraphormerModel.build_model(graph_args)
        # model_param_group = [{'params': model.molecule_model.parameters()},
        #                      {'params': model.graph_pred_linear.parameters(),
        #                       'lr': args.lr * args.lr_scale}]
        optimizer = optim.Adam(model.parameters(), lr=args.lr,
                               weight_decay=args.decay)

    elif args.backbone == 'kvplm':
        graph_args.multi = args.num_tasks
        model = prepare_kvplm_model(graph_args)
        optimizer = optim.Adam(model.parameters(), lr=args.lr,
                               weight_decay=args.decay)

    else:
        assert args.backbone == 'gnn'
        molecule_model = GNN(**vars(graph_args))
        model = GNN_graphpred(args=graph_args, num_tasks=args.num_tasks,
                              molecule_model=molecule_model)
        model_param_group = [{'params': model.molecule_model.parameters()},
                             {'params': model.graph_pred_linear.parameters(),
                              'lr': args.lr * args.lr_scale}]
        optimizer = optim.Adam(model_param_group, lr=args.lr,
                               weight_decay=args.decay)
        if not (args.model_name_or_path == '' or args.model_name_or_path == 'None'):
            model.from_pretrained(args.model_name_or_path)
    return model,optimizer
