"""GEFM adapter preserving pretrained token IDs and native prediction heads.

No vocabulary resizing or newly initialized task head is allowed for the
round-zero control. Raw count matrices and checkpoint dictionaries must use
the same gene identifiers. Upstream architectures are loaded, not reimplemented.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_dictionary(path):
    path = Path(path)
    if path.suffix == '.json':
        value = json.loads(path.read_text())
    else:
        with path.open('rb') as handle:
            value = pickle.load(handle)
    if not isinstance(value, dict):
        raise ValueError('Expected the original checkpoint token/median dictionary')
    return value


class NativeGEFMAdapter:
    def __init__(self, config, rows):
        import anndata
        self.config = config
        self.frozen_view = None
        if config.get('frozen_native_summary') and not config.get('utility_native_input'):
            from .frozen_native_view import FrozenNativeView
            self.frozen_view = FrozenNativeView(config['frozen_native_summary'], config['backbone'],
                assets_root=config.get('native_assets_root'),
                raw_manifest_path=config.get('native_source_manifest', config['manifest']),
                expected_summary_sha256=config.get('expected_native_summary_sha256'))
            self.frozen_view.validate_configuration(config)
        from .donor_native_inputs import MODEL_NAMES, load_assets
        if config['backbone'] not in MODEL_NAMES:
            raise ValueError('Unsupported native GEFM backbone: '+config['backbone'])
        self.kind = config['backbone'] if config['backbone'] in {'scgpt','scbert'} else 'geneformer'
        self.scbert_assets = None
        if self.kind == 'scbert':
            self.scbert_assets, self.scbert_contract = load_assets(config['native_assets_root'],'scbert')
            self.vocab = self.scbert_assets['vocab']
            if not self.frozen_view and not config.get('utility_native_input'):
                raise ValueError('scBERT requires frozen original-panel inputs; no legacy tokenizer fallback')
        else:
            self.vocab = load_dictionary(config['vocab_path'])
        self.utility_assets = None
        if config.get('utility_native_input'):
            from .donor_native_inputs import load_assets
            self.utility_assets, self.utility_contract = load_assets(config['native_assets_root'],config['backbone'])
            if self.vocab != self.utility_assets['vocab']:
                raise ValueError('Utility native dictionary differs from membership checkpoint vocabulary')
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in self.vocab.values()):
            raise ValueError('Vocabulary must map original tokens to integer checkpoint IDs')
        self.checkpoint = config['checkpoint_path']
        if self.kind == 'scgpt':
            from scgpt.model import TransformerModel
            arguments = json.loads(Path(config['model_args_path']).read_text())
            if config.get('cell_microbatch_size',16) < 16 and arguments.get('domain_spec_batchnorm'):
                raise ValueError('Cell microbatching cannot silently change cross-cell batch normalization')
            # Explicit constructor arguments are versioned with the local checkpoint.
            self.model = TransformerModel(ntoken=max(self.vocab.values()) + 1,
                                          vocab=self.vocab, **arguments)
            from .scgpt_checkpoint import load_state, standard_attention_state
            state = load_state(self.checkpoint)
            if not arguments.get('use_fast_transformer', False):
                state = standard_attention_state(state)
            self.model.load_state_dict(state, strict=True)
            self.max_len = int(config.get('max_tokens', 1200))
        elif self.kind == 'scbert':
            from .scbert_assets import load_model
            self.model = load_model(config, self.scbert_assets)
            self.max_len = len(self.scbert_assets['gene_order'])+1
            if int(config.get('max_tokens',self.max_len)) != self.max_len:
                raise ValueError('scBERT gene axis cannot be truncated or resized')
        else:
            from transformers import AutoModelForMaskedLM
            self.model, info = AutoModelForMaskedLM.from_pretrained(
                self.checkpoint, local_files_only=True, output_loading_info=True,
                trust_remote_code=config.get('trust_remote_code', False))
            if info.get('missing_keys') or info.get('mismatched_keys'):
                raise ValueError(f'Pretrained head/weights not fully restored: {info}')
            expected_layers = {'geneformer-v1-10m':6,'geneformer-v1-12l':12}.get(config['backbone'])
            if expected_layers and self.model.config.num_hidden_layers != expected_layers:
                raise ValueError('Geneformer V1 checkpoint depth does not match the selected backbone')
            self.medians = load_dictionary(config['gene_median_path'])
            self.max_len = int(config['max_tokens'])
            if max(self.vocab.values()) >= self.model.get_input_embeddings().num_embeddings:
                raise ValueError('Token dictionary does not match checkpoint embedding table')
        if self.max_len < 3:
            raise ValueError('Native tokenization requires max_tokens >= 3')
        for token in ('<pad>', '<cls>') if self.kind in {'scgpt','scbert'} else ('<pad>', '<mask>'):
            if token not in self.vocab:
                raise ValueError(f'Checkpoint vocabulary lacks required token {token}')
        self.handles = {str(path): anndata.read_h5ad(path, backed='r')
                        for path in sorted({r['h5ad_path'] for r in rows})} if not self.frozen_view else {}
        self.genes = {}
        for path, adata in self.handles.items():
            column = config.get('gene_column')
            genes = adata.var[column].astype(str).to_numpy() if column else adata.var_names.astype(str).to_numpy()
            overlap = sum(g in self.vocab for g in genes) / max(1, len(genes))
            if not self.utility_assets and overlap < config.get('min_gene_overlap_fraction', 0.5):
                raise ValueError(f'Only {overlap:.1%} of genes match the checkpoint vocabulary; check gene_column')
            self.genes[path] = genes

    def _tokens(self, row):
        if self.frozen_view:
            return self.frozen_view.tokens_for_probe(row)
        if self.utility_assets:
            from .donor_native_inputs import checked_counts, geneformer_axis, geneformer_cell, scgpt_cell, scbert_axis, scbert_cell, cell_seed, content_hash
            from scipy import sparse
            data = self.handles[str(row['h5ad_path'])]
            if 'feature_id' not in data.var or 'feature_name' not in data.var:
                raise ValueError('Utility raw data need original gene IDs and symbols')
            order = np.argsort(data.var.feature_id.astype(str).to_numpy())
            ids = data.var.feature_id.astype(str).to_numpy()[order]
            names = data.var.feature_name.astype(str).to_numpy()[order]
            arrays = []
            for index in row['cell_indices']:
                raw = data.X[index]
                raw = raw.toarray().ravel() if sparse.issparse(raw) else np.asarray(raw).ravel()
                raw = checked_counts(raw[order])
                raw_hash = content_hash([ids.tolist(),raw.tolist()])
                if self.kind == 'scgpt':
                    view = scgpt_cell(raw,names,self.vocab,max_tokens=self.max_len,
                        rng=np.random.RandomState(cell_seed(self.config.get('query_seed',1729),self.config['backbone'],raw_hash)))
                elif self.kind == 'scbert':
                    view = scbert_cell(raw,scbert_axis(names,self.utility_assets['gene_order']))
                else:
                    axis = geneformer_axis(ids,self.vocab,self.utility_assets['medians'],self.utility_assets['mapping'])
                    view = geneformer_cell(raw,axis,self.vocab,max_tokens=self.max_len,
                        special_tokens=self.utility_contract['recipe']['include_special_tokens'])
                arrays.append((view['input_ids'],view['values']))
            return arrays
        from scipy import sparse
        path = str(row['h5ad_path'])
        adata, genes = self.handles[path], self.genes[path]
        arrays = []
        for index in row['cell_indices']:
            raw = adata.X[index]
            raw = raw.toarray().reshape(-1) if sparse.issparse(raw) else np.asarray(raw).reshape(-1)
            if (raw < 0).any() or not np.allclose(raw, np.round(raw), atol=1e-5):
                raise ValueError('Native GEFM tokenization requires raw integer counts in AnnData.X')
            selected = np.asarray([i for i, (g, count) in enumerate(zip(genes, raw))
                                   if count > 0 and g in self.vocab
                                   and (self.kind == 'scgpt' or float(self.medians.get(g, 0)) > 0)])
            if not len(selected):
                raise ValueError('No expressed genes match pretrained tokenization')
            total = float(raw.sum())
            normalized = raw[selected].astype(float) / total * 10000
            if self.kind == 'geneformer':
                ranking = normalized / np.asarray([self.medians[g] for g in genes[selected]])
                selected = selected[np.argsort(-ranking, kind='stable')]
                ids = [self.vocab[g] for g in genes[selected]]
                if self.config.get('include_special_tokens', False):
                    ids = [self.vocab['<cls>']] + ids[:self.max_len - 2] + [self.vocab['<eos>']]
                arrays.append((ids[:self.max_len], None))
            else:
                values = np.log1p(normalized)
                cuts = np.quantile(values, np.linspace(0, 1, self.config.get('n_bins', 51) - 1))
                bins = np.digitize(values, cuts[1:-1], right=True) + 1
                # Fixed token selection/order for paired checkpoint comparisons.
                order = np.argsort(-values, kind='stable')[:self.max_len - 1]
                ids = [self.vocab['<cls>']] + [self.vocab[g] for g in genes[selected[order]]]
                arrays.append((ids, [0] + bins[order].tolist()))
        return arrays

    def _batch(self, model, row):
        arrays = self._tokens(row)
        length = max(len(ids) for ids, _ in arrays)
        device = next(model.parameters()).device
        ids = torch.full((len(arrays), length), self.vocab['<pad>'], device=device, dtype=torch.long)
        eligible = torch.zeros_like(ids, dtype=torch.bool)
        values = torch.full_like(ids, float(self.config.get('pad_value', -2)), dtype=torch.float32)
        special = {v for token, v in self.vocab.items() if token.startswith('<') and token.endswith('>')}
        for i, (tokens, expression) in enumerate(arrays):
            ids[i, :len(tokens)] = torch.tensor(tokens, device=device)
            eligible[i, :len(tokens)] = torch.tensor([t not in special for t in tokens], device=device)
            if expression is not None:
                values[i, :len(expression)] = torch.tensor(expression, device=device)
        return ids, values, eligible, ids == self.vocab['<pad>']

    def encode(self, row):
        ids, values, eligible, padding = self._batch(self.model, row)
        if self.kind == 'scgpt':
            return self.model(ids, values, src_key_padding_mask=padding)['cell_emb']
        if self.kind == 'scbert':
            return self.model(ids,return_encodings=True)[:,-1,:]
        result = self.model(input_ids=ids, attention_mask=(~padding).long(),
                            output_hidden_states=True, return_dict=True)
        hidden = result.hidden_states[-1]
        return (hidden * eligible.unsqueeze(-1)).sum(1) / eligible.sum(1, keepdim=True).clamp_min(1)

    def loss_parts(self, model, row):
        """Yield weighted native losses; callers may backpropagate one at a time.

        Weight by masked prediction count, preserving the full16-cell objective
        rather than assigning a different mean to short and long gene lists.
        """
        ids, values, eligible, padding = self._batch(model, row)
        if self.frozen_view and not model.training:
            mask = torch.zeros_like(eligible)
            for i, positions in enumerate(self.frozen_view.masks_for_probe(row)):
                mask[i, positions] = True
        else:
            mask = (torch.rand(ids.shape, device=ids.device) < self.config.get('mask_ratio', .15)) & eligible
        for i in range(len(ids)):
            if not mask[i].any():
                mask[i, eligible[i].nonzero()[0, 0]] = True
        size=int(self.config.get('cell_microbatch_size',len(ids)))
        if size<1:raise ValueError('Cell microbatch size must be positive')
        total=int(mask.sum())
        for start in range(0,len(ids),size):
            local=slice(start,start+size)
            chosen=mask[local];weight=int(chosen.sum())/total
            if self.kind == 'geneformer':
                labels = ids[local].clone().masked_fill(~chosen, -100)
                inputs = ids[local].masked_fill(chosen, self.vocab['<mask>'])
                loss=model(input_ids=inputs, attention_mask=(~padding[local]).long(), labels=labels).loss
            elif self.kind == 'scbert':
                inputs = ids[local].masked_fill(chosen,self.vocab['<pad>'])
                logits = model(inputs)
                loss = F.cross_entropy(logits[chosen],ids[local][chosen])
            else:
                masked_values = values[local].masked_fill(chosen, float(self.config.get('mask_value', -1)))
                outputs = model(ids[local], masked_values, src_key_padding_mask=padding[local])
                loss=F.mse_loss(outputs['mlm_output'][chosen], values[local][chosen])
            yield loss*weight

    def loss(self, model, row):
        return sum(self.loss_parts(model,row))

    def metadata(self):
        from .io import sha256
        return {'adapter': 'native_' + self.kind, 'checkpoint_id': self.checkpoint,
                'vocabulary_sha256': sha256(Path(self.config['native_assets_root'])/'scbert/gene_order.json'
                    if self.kind=='scbert' else self.config['vocab_path']),
                'vocabulary_resized': False, 'prediction_head_reinitialized': False,
                'candidate_unit': 'single_donor_probe_minibatch',
                'experimental_status': 'real_data_run',
                'objective': {'geneformer':'masked_gene_lm','scgpt':'masked_expression_mse',
                              'scbert':'masked_expression_bin_ce'}[self.kind],
                'historical_protocol_equivalence': False,
                'frozen_native_input_consumed': self.frozen_view is not None,
                'evaluation_masks_frozen': self.frozen_view is not None,
                'utility_uses_official_native_kernels': self.utility_assets is not None}
