"""Strict whole-human checkpoint support without new genes or initialized heads."""
from __future__ import annotations

import inspect


def load_state(path):
    import torch
    kwargs = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        kwargs['weights_only'] = True
    state = torch.load(path, **kwargs)
    for wrapper in ('state_dict', 'model_state_dict'):
        if isinstance(state, dict) and wrapper in state:
            state = state[wrapper]
            break
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError('Expected the official tensor state_dict, not HTML or an arbitrary checkpoint object')
    return state


def standard_attention_state(state):
    """Official scGPT load_pretrained compatibility: Wqkv -> in_proj_.

    This renames keys only, preserving every tensor and requiring strict loading.
    https://github.com/bowang-lab/scGPT/blob/main/scgpt/utils/util.py
    """
    result = {}
    strip_module = all(k.startswith('module.') for k in state)
    for name, value in state.items():
        key = name.removeprefix('module.') if strip_module else name
        key = key.replace('self_attn._impl.Wqkv.', 'self_attn.in_proj_')
        key = key.replace('self_attn.Wqkv.', 'self_attn.in_proj_')
        key = key.replace('self_attn._impl.out_proj.', 'self_attn.out_proj.')
        if key in result:
            raise ValueError('Ambiguous checkpoint key conversion')
        result[key] = value
    return result


def constructor_arguments(arguments, state):
    required = {'d_model': 'embsize', 'nhead': 'nheads', 'd_hid': 'd_hid',
                'nlayers': 'nlayers', 'nlayers_cls': 'n_layers_cls'}
    result = {}
    for target, original in required.items():
        value = arguments.get(target, arguments.get(original))
        if value is None:
            raise ValueError(f'Official args.json lacks {original}/{target}; do not guess an architecture')
        result[target] = int(value)
    for name in ('dropout', 'pad_value', 'input_emb_style', 'n_input_bins', 'cell_emb_style',
                 'mvc_decoder_style', 'ecs_threshold', 'pre_norm'):
        if name in arguments:
            result[name] = arguments[name]
    result.update(pad_token='<pad>', use_fast_transformer=False,
                  do_mvc=any(k.startswith('mvc_decoder.') for k in state),
                  do_dab=any(k.startswith('grad_reverse_discriminator.') for k in state),
                  explicit_zero_prob=any('.zero_logit.' in k or '.W_zero_logit.' in k for k in state))
    if any(k.startswith(('batch_encoder.', 'dsbn.')) for k in state) or result['do_dab']:
        raise ValueError('This checkpoint requires batch/domain labels; use the original whole-human checkpoint')
    if 'value_encoder.embedding.weight' in state:
        result.update(input_emb_style='category', n_input_bins=int(state['value_encoder.embedding.weight'].shape[0]))
    output = state.get('cls_decoder.out_layer.weight')
    if output is not None:
        result['n_cls'] = int(output.shape[0])
    return result
