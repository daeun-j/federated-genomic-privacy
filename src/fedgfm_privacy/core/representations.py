"""Native representation export and grouped locus/site identifiability diagnostics."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

from .io import write_json, sha256


def export_representations(config, checkpoint, rows, output):
    import torch
    from .adapters import build_adapter, set_mode
    from .training import load_parameters,load_buffers
    state = torch.load(checkpoint, map_location='cpu')
    config = {**config, **state.get('config', {}), 'device': config['device']}
    from .protocol import verify_inputs
    verify_inputs(config)
    torch.manual_seed(config['seed'])
    adapter = build_adapter(config, rows)
    load_parameters(adapter.model, state['trainable_parameters'])
    if state.get('public_buffers') is not None:load_buffers(adapter.model,state['public_buffers'])
    set_mode(adapter.model, False, config['device'])
    arrays = []
    with torch.no_grad():
        for row in rows:
            value = adapter.encode(row).detach().cpu().numpy()
            if value.ndim != 2 or not np.isfinite(value).all():
                raise ValueError('Expected finite native embeddings')
            arrays.append(value.mean(axis=0))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, embeddings=np.stack(arrays),
        donors=np.asarray([r['donor_id'] for r in rows]), sites=np.asarray([r['site'] for r in rows]),
        loci=np.asarray([f"{r.get('chromosome','')}:{r.get('start','')}:{r.get('end','')}" for r in rows]),
        candidate_ids=np.asarray([r['candidate_id'] for r in rows]))
    write_json(str(output) + '.protocol.json', {'checkpoint_sha256': sha256(checkpoint),
        'aggregation': 'mean_unmasked_cell_or_sequence_hidden_states',
        'scope': 'representation_diagnostics_not_membership_or_cohort_disclosure',
        'adapter': adapter.metadata()})


def diagnostics(path, *, permutations=100, seed=42):
    data = np.load(path, allow_pickle=False)
    x, donors = data['embeddings'], data['donors'].astype(str)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite representations')
    hashes = [hashlib.sha256(v.tobytes()).hexdigest() for v in x]
    result = {'records': len(x), 'unique_exact_embeddings': len(set(hashes)),
              'scope': 'heldout_representation_identifiability_not_membership', 'tests': []}
    rng = np.random.default_rng(seed)
    for target in ('sites', 'loci'):
        labels = data[target].astype(str)
        if len(set(labels)) < 2 or len(set(donors)) < 2:
            result['tests'].append({'target': target, 'status': 'insufficient_classes_or_donors'})
            continue
        folds = list(GroupKFold(n_splits=min(5, len(set(donors)))).split(x, labels, donors))
        if any(len(set(labels[fit])) < 2 or set(labels[test]) - set(labels[fit]) for fit, test in folds):
            result['tests'].append({'target': target, 'status': 'class_coverage_prevents_grouped_prediction'})
            continue
        def predict(y):
            values = np.empty(len(y), dtype=y.dtype)
            for fit, test in folds:
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
                model.fit(x[fit], y[fit])
                values[test] = model.predict(x[test])
            return values
        predicted = predict(labels)
        observed = float(balanced_accuracy_score(labels, predicted))
        null = []
        if target == 'sites' and all(len(set(labels[donors == d])) == 1 for d in set(donors)):
            unique = sorted(set(donors))
            donor_labels = np.asarray([labels[donors == d][0] for d in unique])
            for _ in range(permutations):
                mapping = dict(zip(unique, rng.permutation(donor_labels)))
                y = np.asarray([mapping[d] for d in donors])
                try:
                    null.append(float(balanced_accuracy_score(y, predict(y))))
                except ValueError:
                    continue
        result['tests'].append({'target': target, 'group_split': 'donor_disjoint',
            'balanced_accuracy': observed, 'macro_f1': float(f1_score(labels, predicted, average='macro')),
            'permutation_replicates': len(null),
            'permutation_p': float((1 + sum(v >= observed for v in null)) / (1 + len(null))) if null else None,
            'status': 'diagnostic_not_a_privacy_guarantee'})
    return result
