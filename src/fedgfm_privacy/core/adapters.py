"""Explicit adapters connecting the donor-aware driver to the research backbones."""
from __future__ import annotations

import importlib
import re
from pathlib import Path

import torch
import torch.nn.functional as F


def named_parameters(model):
    seen = set()
    for name, parameter in model.named_parameters():
        seen.add(id(parameter))
        yield name, parameter
    for name, value in vars(model).items():
        if not isinstance(value, dict):
            continue
        for key, module in value.items():
            if isinstance(module, torch.nn.Module):
                for child_name, parameter in module.named_parameters():
                    if id(parameter) not in seen:
                        seen.add(id(parameter))
                        yield f'{name}.{key}.{child_name}', parameter


def set_mode(model, training, device):
    model.train(training)
    model.to(device)
    for value in vars(model).values():
        if isinstance(value, dict):
            for module in value.values():
                if isinstance(module, torch.nn.Module):
                    module.train(training)
                    module.to(device)


def named_buffers(model):
    seen = set()
    for name, value in model.named_buffers():
        seen.add(id(value))
        yield name, value
    for name, value in vars(model).items():
        if isinstance(value, dict):
            for key, module in value.items():
                if isinstance(module, torch.nn.Module):
                    for child_name, buffer in module.named_buffers():
                        if id(buffer) not in seen:
                            seen.add(id(buffer))
                            yield f'{name}.{key}.{child_name}', buffer


class TinyAdapter:
    """Synthetic plumbing check only; never a genomic benchmark result."""

    def __init__(self, config, rows):
        self.model = torch.nn.Sequential(torch.nn.Linear(len(rows[0]['features']), 16),
                                         torch.nn.Tanh(), torch.nn.Linear(16, 2))

    def loss(self, model, row):
        device = next(model.parameters()).device
        x = torch.tensor(row['features'], dtype=torch.float32, device=device).unsqueeze(0)
        label = torch.tensor([int(row['label'])], device=device)
        return F.cross_entropy(model(x), label)

    def metadata(self):
        return {'adapter': 'synthetic_tiny', 'experimental_status': 'smoke_test_only'}

    def encode(self, row):
        device = next(self.model.parameters()).device
        return self.model[:-1](torch.tensor(row['features'], dtype=torch.float32, device=device).unsqueeze(0))




class GSFMAdapter:
    def __init__(self, config, rows):
        from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer
        defaults = {
            'hyenadna-small': 'LongSafari/hyenadna-small-32k-seqlen-hf',
            'hyenadna-medium': 'LongSafari/hyenadna-medium-450k-seqlen-hf',
            'hyenadna-large': 'LongSafari/hyenadna-large-1m-seqlen-hf',
            'dnabert2': 'quietflamingo/dnabert2-no-flashattention',
            'generator-v2-1.2b': 'GenerTeam/GENERator-v2-eukaryote-1.2b-base',
        }
        checkpoint = config.get('checkpoint_path') or defaults[config['backbone']]
        if str(checkpoint).startswith('/') and not Path(checkpoint).is_dir():
            raise FileNotFoundError(f'GSFM checkpoint directory missing: {checkpoint}')
        local = config.get('local_files_only', Path(checkpoint).is_dir())
        kwargs = {'trust_remote_code': config.get('trust_remote_code', True),
                  'local_files_only': local}
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, **kwargs)
        self.task = config.get('objective', 'MLM' if config['backbone'] == 'dnabert2' else 'NTP')
        constructor = AutoModelForMaskedLM if self.task == 'MLM' else AutoModelForCausalLM
        if config['backbone']=='dnabert2':
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            constructor=get_class_from_dynamic_module('bert_layers.BertForMaskedLM',checkpoint,local_files_only=True)
            kwargs['config']=constructor.config_class.from_pretrained(checkpoint,local_files_only=True)
        if config['backbone']=='generator-v2-1.2b':
            kwargs.update(torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2')

        if config.get('study_profile') == 'donor_membership_v4':
            self.model, self.weight_loading = constructor.from_pretrained(checkpoint, **kwargs, output_loading_info=True)
            if self.weight_loading.get('missing_keys') or self.weight_loading.get('mismatched_keys'):
                raise ValueError('V4 original pretrained head/weights not fully restored: ' + str(self.weight_loading))
            self.model = self.model.to(config['device'])
        else:
            self.model = constructor.from_pretrained(checkpoint, **kwargs).to(config['device'])
        self.max_tokens = int(config.get('max_tokens', 12000))
        if config.get('lora'):
            from peft import LoraConfig, get_peft_model
            self.model = get_peft_model(self.model, LoraConfig(**config['lora']))
        self.checkpoint = str(getattr(self.model.config, '_name_or_path', config['backbone']))

    def loss(self, model, row):
        device = next(model.parameters()).device
        batch = self.tokenizer(row['sequence'], return_tensors='pt', truncation=False)
        batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        if batch['input_ids'].shape[-1] > self.max_tokens:
            raise ValueError('Candidate exceeds max_tokens; choose a compatible backbone/window length explicitly')
        ids = batch['input_ids']
        labels = ids.clone()
        if self.task == 'MLM':
            eligible = torch.ones_like(ids, dtype=torch.bool)
            for token in self.tokenizer.all_special_ids:
                eligible &= ids != token
            mask = (torch.rand_like(ids, dtype=torch.float32) < 0.15) & eligible
            if not mask.any():
                positions = eligible.nonzero()
                if not len(positions):
                    raise ValueError('Candidate contains no prediction tokens')
                mask[tuple(positions[0])] = True
            labels[~mask] = -100
            batch['input_ids'] = ids.masked_fill(mask, self.tokenizer.mask_token_id)
        outputs = model(**batch)
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
        if self.task == 'NTP':
            logits, labels = logits[:, :-1], labels[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)

    def metadata(self):
        weights = list(named_parameters(self.model))
        return {'adapter': 'research_gsfm', 'checkpoint_id': self.checkpoint,
                'resolved_checkpoint_commit': getattr(self.model.config, '_commit_hash', None),
                'objective': self.task, 'max_tokens': self.max_tokens,
                'original_weight_loading_info':getattr(self,'weight_loading',None),
                'finetuning_mode': getattr(self, 'finetuning_mode', 'native'),
                'total_parameters': sum(p.numel() for _, p in weights),
                'trainable_parameters': sum(p.numel() for _, p in weights if p.requires_grad),
                'frozen_parameter_tensors': sum(not p.requires_grad for _, p in weights),
                'truncation': False, 'experimental_status': 'real_data_run'}

    def encode(self, row):
        device = next(self.model.parameters()).device
        batch = self.tokenizer(row['sequence'], return_tensors='pt', truncation=False)
        batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        if batch['input_ids'].shape[-1] > self.max_tokens:
            raise ValueError('Utility sequence exceeds max_tokens; do not silently truncate')
        outputs = self.model(**batch, output_hidden_states=True, return_dict=True)
        hidden = getattr(outputs, 'hidden_states', None)
        if hidden is None:
            raise ValueError('Backbone does not expose hidden_states; provide a native adapter.encode')
        values = hidden if isinstance(hidden, torch.Tensor) else hidden[-1]
        mask = batch.get('attention_mask', torch.ones_like(batch['input_ids'])).bool()
        for token in self.tokenizer.all_special_ids:
            mask &= batch['input_ids'] != token
        if not mask.any():
            raise ValueError('No non-special tokens available for mean pooling')
        return (values * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)




def build_adapter(config, rows):
    mode = config.get('finetuning_mode')
    if mode not in (None, 'full'):
        raise ValueError('finetuning_mode must be full when explicitly declared')
    if mode == 'full' and (config.get('lora') or config.get('trainable_regex')):
        raise ValueError('Full-parameter tuning cannot use LoRA or a trainable parameter filter')
    key = config['adapter']
    if key == 'tiny':
        adapter = TinyAdapter(config, rows)
    elif key == 'gsfm':
        adapter = GSFMAdapter(config, rows)
    elif key == 'gefm':
        from .native_gefm import NativeGEFMAdapter
        adapter = NativeGEFMAdapter(config, rows)
    else:
        module, name = key.split(':', 1)
        adapter = getattr(importlib.import_module(module), name)(config, rows)
    pattern = config.get('trainable_regex')
    if mode == 'full':
        if getattr(adapter.model, 'peft_config', None):
            raise ValueError('Full-parameter tuning requires the original backbone, not a PEFT checkpoint')
        # Include the original embedding and prediction head as well as the
        # backbone. Some upstream constructors freeze parameters by default.
        for _, parameter in named_parameters(adapter.model):
            parameter.requires_grad_(True)
    elif pattern:
        for name, parameter in named_parameters(adapter.model):
            parameter.requires_grad_(bool(re.search(pattern, name)))
    if not any(p.requires_grad for _, p in named_parameters(adapter.model)):
        raise ValueError('No trainable parameters selected')
    if mode == 'full':
        # Guard against upstream constructors or wrappers that re-freeze tensors.
        frozen = [n for n, p in named_parameters(adapter.model) if not p.requires_grad]
        if frozen:
            raise ValueError(f'Full fine-tuning requested but {len(frozen)} parameter tensors are frozen, e.g. {frozen[:3]}')
    adapter.finetuning_mode = mode or ('lora' if config.get('lora') else 'native')
    set_mode(adapter.model, False, config['device'])
    return adapter
