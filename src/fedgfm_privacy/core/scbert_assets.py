"""Register local original scBERT assets without downloading or fabricating weights."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import contextlib
import os
import sys
import importlib
import re

import numpy as np

from .donor_native_inputs import atomic_json, digest


def register(root, *, upstream_repo, gene_order, gene2vec, args, provenance):
    root, repo = Path(root).resolve(), Path(upstream_repo).resolve()
    evidence = json.loads(Path(provenance).read_text())
    required_evidence=('gene_order_source','checkpoint_source','gene2vec_source','upstream_commit')
    if any(not evidence.get(k) or 'REPLACE_' in evidence[k] for k in required_evidence):
        raise ValueError('Record original gene-order and checkpoint download origins')
    if not re.fullmatch(r'[0-9a-f]{40}',evidence['upstream_commit']):
        raise ValueError('Record the full original scBERT source commit')
    names = json.loads(Path(gene_order).read_text())
    settings = json.loads(Path(args).read_text())
    if not isinstance(names, list) or not names or any(not isinstance(g, str) or not g for g in names) or len(set(names)) != len(names):
        raise ValueError('Gene order must be the original unique Panglao feature list')
    matrix = np.load(gene2vec, allow_pickle=False)
    if matrix.shape != (len(names), int(settings['dim'])) or not np.isfinite(matrix).all():
        raise ValueError('Original gene2vec matrix shape/values disagree with constructor')
    if int(settings['gene_num']) != len(names) or int(settings['bin_num']) != 5:
        raise ValueError('scBERT gene panel or original5-bin recipe mismatch')
    sources = {p.relative_to(repo).as_posix(): p for p in (repo/'performer_pytorch').rglob('*.py')}
    if 'performer_pytorch/performer_pytorch.py' not in sources or 'performer_pytorch/__init__.py' not in sources:
        raise ValueError('Supply the original scBERT repository, not the generic Performer package')
    for name in ('preprocess.py', 'pretrain.py', 'LICENSE'):
        if not (repo/name).is_file():raise ValueError('Original upstream source missing: '+name)
        sources[name] = repo/name
    values = {'scbert/gene_order.json': Path(gene_order), 'scbert/args.json': Path(args),
              'scbert/data/gene2vec_16906.npy': Path(gene2vec),
              'scbert/provenance.json': Path(provenance)}
    values.update({'scbert/upstream/'+name: path for name, path in sources.items()})
    manifest_path = root/'asset_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'files': {}}
    for name, source in values.items():
        target = root/name
        if target.exists() and digest(target) != digest(source):
            raise ValueError('Do not overwrite a frozen native asset: '+name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():shutil.copyfile(source, target)
        manifest['files'][name] = {'sha256': digest(target), 'url': str(source),
                                   'origin_provenance': evidence, 'model_weights_downloaded': False}
    (root/'scbert/runtime').mkdir(exist_ok=True)
    manifest['scbert_source_files'] = sorted('scbert/upstream/'+name for name in sources)
    manifest['scbert_checkpoint_overlap_status'] = evidence.get('OneK1K_overlap_status', 'unresolved')
    manifest['model_weights_downloaded'] = False
    if manifest_path.exists():
        # Keep the previous asset inventory recoverable; existing freezes bind its hash.
        history = manifest_path.with_name('asset_manifest.before_scbert.'+digest(manifest_path)[:12]+'.json')
        if not history.exists():shutil.copyfile(manifest_path, history)
    atomic_json(manifest_path, manifest)
    return manifest


def load_scbert_assets(root, manifest):
    required = ['scbert/gene_order.json','scbert/args.json','scbert/data/gene2vec_16906.npy',
                'scbert/provenance.json', *manifest.get('scbert_source_files', [])]
    if not manifest.get('scbert_source_files'):
        raise ValueError('Register the original scBERT source tree before native export')
    verified = {}
    for name in required:
        path = (root/name).resolve()
        if not path.is_relative_to(root) or digest(path) != manifest.get('files', {}).get(name, {}).get('sha256'):
            raise ValueError('Missing or changed original scBERT asset: '+name)
        verified[name] = digest(path)
    args = json.loads((root/'scbert/args.json').read_text())
    genes = json.loads((root/'scbert/gene_order.json').read_text())
    if len(genes) != int(args['gene_num']) or len(set(genes)) != len(genes) or int(args['bin_num']) != 5:
        raise ValueError('scBERT original panel/settings changed')
    matrix = np.load(root/'scbert/data/gene2vec_16906.npy', allow_pickle=False)
    if matrix.shape != (len(genes), int(args['dim'])) or not np.isfinite(matrix).all():
        raise ValueError('Invalid original scBERT gene2vec asset')
    # scBERT uses expression-bin IDs rather than a gene-token dictionary:
    # 0 is unexpressed (and the appended cell token), 6 is mask/ignore.
    vocab = {'<cls>': 0, **{'bin'+str(i): i for i in range(1, 6)}, '<pad>': 6}
    loaded = {'vocab': vocab, 'gene_order': genes, 'args': args}
    contract = {'model': 'scbert', 'recipe': {'kind':'scbert','max_tokens':len(genes)+1,
        'gene_column':'feature_name','n_bins':5,'include_special_tokens':True,
        'normalize_total':10000,'log_base':2,'integer_binning':'floor_then_clip_5',
        'query_mask_ratio':.15,'query_mask_policy':'nonzero_bins_only_excluding_appended_cell_token',
        'gene_axis':'original_Panglao_order_no_HVG','missing_panel_genes':'zero',
        'ambiguous_source_symbols':'error','projection_policy':'original_checkpoint_matrices_fixed'},
        'official_asset_sha256':verified,'asset_manifest_sha256':digest(root/'asset_manifest.json'),
        'original_token_ids_preserved':True,'tokens_appended':False,'vocabulary_resized':False,
        'model_weights_loading_verified':False,'pretraining_pipeline_equivalence_claimed':False,
        'OneK1K_pretraining_exclusion_certified':False}
    return loaded, contract


def load_model(config, assets):
    """Load the original upstream architecture and full masked-bin head strictly."""
    import torch
    root = Path(config['native_assets_root']).resolve()/'scbert'
    upstream = root/'upstream'
    existing = sys.modules.get('performer_pytorch')
    if existing is not None and not Path(existing.__file__).resolve().is_relative_to(upstream):
        raise ValueError('A different performer_pytorch is already imported; use a fresh scBERT process')
    sys.path.insert(0,str(upstream))
    try:
        module = importlib.import_module('performer_pytorch')
    finally:
        sys.path.pop(0)
    args = assets['args']
    constructor = {k:args[k] for k in ('dim','depth','heads','local_attn_heads')}
    # Original upstream reads ../data/gene2vec_16906.npy relative to cwd.
    # This is a single-model worker, not a thread-safe shared constructor.
    (root/'runtime').mkdir(exist_ok=True)
    with _working_directory(root/'runtime'):
        model = module.PerformerLM(num_tokens=7,max_seq_len=len(assets['gene_order'])+1,
            g2v_position_emb=True,**constructor)
    checkpoint = torch.load(config['checkpoint_path'],map_location='cpu',weights_only=True)
    state = checkpoint.get('model_state_dict',checkpoint)
    if not isinstance(state,dict) or not state:
        raise ValueError('scBERT checkpoint has no original model_state_dict')
    if all(k.startswith('module.') for k in state):
        state = {k[len('module.'):]:v for k,v in state.items()}
    matrix=np.load(root/'data/gene2vec_16906.npy',allow_pickle=False)
    expected=torch.from_numpy(np.concatenate((matrix,np.zeros((1,matrix.shape[1]))),axis=0))
    position=state.get('pos_emb.emb.weight')
    if (position is None or position.shape!=expected.shape
            or not torch.equal(position.cpu(),expected.to(position.dtype))):
        raise ValueError('Original gene2vec asset differs from checkpoint positional embeddings')
    model.load_state_dict(state,strict=True)
    model.fix_projection_matrices_()
    return model


@contextlib.contextmanager
def _working_directory(path):
    previous = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)
