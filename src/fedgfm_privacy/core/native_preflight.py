"""Explicit v4 run contract; legacy five-role callers remain unchanged."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .io import read_records, write_json, sha256
from .cohort_contract import ROLES, stable


def validate_rows(rows, config=None):
    if not rows:
        raise ValueError('Empty v4 manifest')
    ids, donors, owners, slots = set(), {}, defaultdict(set), defaultdict(list)
    for row in rows:
        if row.get('profile') != 'donor_membership_v4' or row.get('split') not in ROLES:
            raise ValueError('Explicit v4 profile and role required')
        if row['candidate_id'] in ids:
            raise ValueError('Duplicate v4 candidate ID')
        ids.add(row['candidate_id'])
        person = (row['split'], row['site'], row['family'])
        if row['donor_id'] in donors and donors[row['donor_id']] != person:
            raise ValueError('A v4 person crosses role/site/family')
        donors[row['donor_id']] = person
        if int(row.get('member', -1)) != int(row['split'] in {'train','shadow_train'}):
            raise ValueError('V4 labels do not match frozen planned roles')
        if row['family'] == 'GSFM':
            value = hashlib.sha256(row['sequence'].encode()).hexdigest()
            if value != row['sequence_hash']:
                raise ValueError('Real haplotype sequence changed')
            owners[value].add(row['donor_id'])
        else:
            if row.get('n_cells') != 16 or len(row.get('cell_indices', [])) != 16:
                raise ValueError('GEFM v4 needs a sixteen-cell single-donor probe')
            for value in row['cell_profile_hashes']:
                owners['cell:' + value].add(row['donor_id'])
        slots[row['donor_id']].append(row)
    if any(len(value) > 1 for value in owners.values()):
        raise ValueError('Exact raw input content is shared across retained v4 people')
    for group in slots.values():
        if len(group) != 4:
            raise ValueError('V4 query budget must be four units for every retained person')
        if group[0]['family'] == 'GSFM':
            positions = {(r['chromosome'], r['start'], r['end'], r['haplotype']) for r in group}
            loci = {(r['chromosome'], r['start'], r['end']) for r in group}
            if len(positions) != 4 or len(loci) != 2:
                raise ValueError('GSFM requires two common loci and both actual haplotypes')
    counts = dict(Counter(value[0] for value in donors.values()))
    if config:
        expected = config.get('expected_role_counts')
        if expected and any(counts.get(role, 0) != expected.get(role, 0) for role in ROLES):
            raise ValueError('Actual v4 counts differ from the planned allocation')
        if config.get('evaluation_mode') == 'retrospective_frozen_attacker_ROC' and counts.get('calibration_nonmember', 0):
            raise ValueError('Retrospective v4 primary arm does not silently reuse calibration donors')
    return {'role_counts':counts, 'donors':len(donors), 'units':len(rows),
            'raw_cross_person_exact_content':0, 'actual_FL_exposures_verified':False}


def validate_experiment_rows(config, rows):
    if config.get('study_profile') == 'donor_membership_v4':
        return validate_rows(rows, config)
    from .data import validate_splits
    return validate_splits(rows)


def native_binding(config):
    fields = ('backbone','adapter','checkpoint_path','vocab_path','gene_median_path',
        'model_args_path','max_tokens','objective','lora','trainable_regex',
        'native_source_manifest','frozen_native_summary','expected_native_summary_sha256',
        'native_assets_root','gene_column','n_bins','include_special_tokens','cell_microbatch_size')
    value = {key:config.get(key) for key in fields}
    if 'finetuning_mode' in config:
        value['finetuning_mode'] = config['finetuning_mode']
    value['source_manifest_sha256'] = sha256(config.get('native_source_manifest', config['manifest']))
    return stable(value)


def require_native_preflight(config):
    path = Path(config.get('native_preflight_file', ''))
    if not path.is_file():
        raise ValueError('V4 real training requires its native forward/backward preflight first')
    report = json.loads(path.read_text())
    if report.get('status') != 'native_forward_backward_passed' or report.get('input_binding') != native_binding(config):
        raise ValueError('Native preflight is failed, stale, or bound to different inputs')
    for filename, expected in report['checkpoint_file_sha256'].items():
        if sha256(filename) != expected:
            raise ValueError('Pretrained model or tokenizer changed after native preflight: ' + filename)


def native_preflight(config, output):
    """Check real native inputs without an optimizer or changing pretrained weights."""
    import torch
    from .adapters import build_adapter, set_mode, named_parameters
    from .protocol import verify_inputs
    verify_inputs(config)
    rows = read_records(config['manifest'])
    report = validate_rows(rows, config)
    if config['adapter'] == 'tiny':
        raise ValueError('A synthetic adapter cannot certify biological native inputs')
    if config['adapter'] == 'gefm' and not config.get('frozen_native_summary'):
        raise ValueError('V4 GEFM must consume a checked FrozenNativeView, not legacy retokenization')
    checkpoint = Path(config['checkpoint_path'])
    if not checkpoint.exists():
        raise FileNotFoundError('Download the real local pretrained checkpoint first: ' + str(checkpoint))
    parent = checkpoint if checkpoint.is_dir() else checkpoint.parent
    files = [p for p in parent.rglob('*') if p.is_file() and p.suffix in
             {'.bin','.pt','.pth','.safetensors','.json','.py','.txt','.model'}]
    if not any(p.suffix in {'.bin','.pt','.pth','.safetensors'} for p in files):
        raise ValueError('No original checkpoint weights found')
    before = {str(p.resolve()):sha256(p) for p in files}
    adapter = build_adapter(config, rows)
    token_lengths, native_owners = [], defaultdict(set)
    if config['adapter'] == 'gsfm':
        for row in rows:
            tokens = adapter.tokenizer(row['sequence'], truncation=False)['input_ids']
            if not tokens or len(tokens) > adapter.max_tokens:
                raise ValueError('Complete locus exceeds native token budget; no crop/truncation permitted')
            native_owners[stable(tokens)].add(row['donor_id'])
            token_lengths.append((len(tokens), row['candidate_id']))
        collisions = sum(len(v) > 1 for v in native_owners.values())
        if collisions:
            raise ValueError('Tokenizer creates cross-donor identical inputs; require a separately declared source-only arm')
        longest = max(token_lengths)[1]
        sample = next(r for r in rows if r['candidate_id'] == longest)
    else:
        view = adapter.frozen_view
        native_groups = view.entry['native_input_groups_shared_across_donors']
        report['GEFM_native_shared_input_groups_reported_not_dropped'] = native_groups
        sample = max(rows, key=lambda r:max(len(ids) for ids, _ in view.tokens_for_probe(r)))
        report['frozen_view'] = view.metadata()
    set_mode(adapter.model, False, config['device'])
    parts=adapter.loss_parts(adapter.model,sample) if hasattr(adapter,'loss_parts') else [adapter.loss(adapter.model,sample)]
    loss_value=0.
    for loss in parts:
        if not torch.isfinite(loss):raise ValueError('Nonfinite original-checkpoint loss')
        loss_value+=float(loss.detach());loss.backward()
    grads = [p.grad for _, p in named_parameters(adapter.model) if p.requires_grad and p.grad is not None]
    if not grads or any(not torch.isfinite(g).all() for g in grads):
        raise ValueError('Native trainable gradient is missing or nonfinite')
    adapter.model.zero_grad(set_to_none=True)
    if any(sha256(path) != value for path, value in before.items()):
        raise ValueError('A model file changed during preflight')
    report.update(status='native_forward_backward_passed', input_binding=native_binding(config),
        checkpoint_file_sha256=before, longest_probe_loss=loss_value,
        native_token_min=min(n for n,_ in token_lengths) if token_lengths else None,
        native_token_max=max(n for n,_ in token_lengths) if token_lengths else None,
        optimizer_steps=0, pretrained_overlap_absence_certified=False,
        adapter_metadata=adapter.metadata())
    write_json(output, report)
    return report
