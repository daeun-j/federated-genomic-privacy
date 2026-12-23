"""Predeclared metadata balance and shadow-only confounding diagnostics.

These diagnostics do not establish model membership leakage. Model scores are
reported as not run until supplied; target outcomes never fit or choose the
metadata models, feature recipe, orientation, seed, or balancing objective.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .donor_roles import ROLES, ROLE_NAMES, validate_donor_roles

BALANCE_POLICY = 'fixed_metadata_within_signature_greedy_pair_swaps_v1'
MAX_BALANCE_STEPS = 200
MIN_OBJECTIVE_IMPROVEMENT = 1e-10
FORBIDDEN_COVARIATES = {'split', 'role', 'member', 'target_member', 'shadow_member', 'target_in_training',
    'score', 'model_score', 'mia_score', 'attack_score', 'target_auc', 'target_auroc', 'prediction'}
QC_ALIASES = {'median_library_size': ('median_library_size', 'library_size_median'),
              'median_detected_genes': ('median_detected_genes', 'detected_genes_median'),
              'mitochondrial_fraction': ('mitochondrial_fraction', 'mito_fraction')}


def _stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _text(value):
    return '__missing__' if value is None or str(value).strip().lower() in {'', 'none', 'nan', 'na', 'unknown'} else str(value)


def _labels(role):
    scope = 'target' if role in {'train', 'holdout'} else 'shadow' if role in {'shadow_train', 'shadow_holdout'} else None
    return {'split': role, 'role_name': ROLE_NAMES[role], 'evaluation_scope': scope,
        'target_in_training': role == 'train', 'shadow_in_training': role == 'shadow_train',
        'target_member': int(role == 'train') if scope == 'target' else None,
        'shadow_member': int(role == 'shadow_train') if scope == 'shadow' else None,
        'member': int(role in {'train', 'shadow_train'}) if scope else None}


def covariates_from_raw_units(units, donor_column='canonical_subject_code', batch_column=None):
    """Read final raw query cells; no model features, roles, or guessed batches.

    Raw units must be pre-membership. ``source_study``/``study_id`` can be
    attached by the evidence-backed roster before this call. Batch metadata is
    read only from the explicitly supplied observed column; None stays absent.
    """
    import anndata
    from scipy import sparse
    by_file, per_person = defaultdict(list), defaultdict(lambda: defaultdict(list))
    seen = set()
    for unit in units:
        if {'split', 'member', 'target_member', 'shadow_member'} & set(unit):
            raise ValueError('Compute balancing covariates from raw units before membership labels')
        indices, ids = unit['cell_indices'], unit['cell_ids']
        if len(indices) != int(unit['n_cells']) or len(ids) != len(indices):
            raise ValueError('Raw query cell metadata has an inconsistent budget')
        path = str(Path(unit['h5ad_path']).resolve())
        for index, cell in zip(indices, ids):
            key = path, int(index)
            if key in seen:
                raise ValueError('A physical cell is repeated in balancing query units')
            seen.add(key)
            by_file[path].append((int(index), str(cell), unit))
    global_cells = set()
    for path, selected in sorted(by_file.items()):
        data = anndata.read_h5ad(path, backed='r')
        try:
            if donor_column not in data.obs:
                raise ValueError('Raw H5AD lacks documented canonical donor identities')
            if 'feature_name' in data.var:
                mitochondrial = np.asarray([str(g).upper().startswith('MT-') for g in data.var['feature_name']], dtype=bool)
                mito_status = 'observed_feature_names' if mitochondrial.any() else 'feature_names_have_no_MT_genes'
            else:
                mitochondrial = None
                mito_status = 'feature_name_metadata_unavailable'
            selected.sort(key=lambda item: item[0])
            for offset in range(0, len(selected), 512):
                chunk = selected[offset:offset + 512]
                matrix = sparse.csr_matrix(data.X[[r[0] for r in chunk], :])
                matrix.sum_duplicates(); matrix.eliminate_zeros()
                if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
                    raise ValueError('Raw balancing covariates require finite nonnegative counts')
                totals = np.asarray(matrix.sum(axis=1)).reshape(-1)
                detected = np.diff(matrix.indptr)
                mito = (np.asarray(matrix[:, mitochondrial].sum(axis=1)).reshape(-1) / totals
                        if mitochondrial is not None and mitochondrial.any() else None)
                for i, (index, cell_id, unit) in enumerate(chunk):
                    obs = data.obs.iloc[index]
                    donor = str(unit['donor_id'])
                    if str(obs[donor_column]) != donor or str(data.obs_names[index]) != cell_id:
                        raise ValueError('Raw balancing query includes another donor or wrong cell ID')
                    physical = ('census', str(obs['soma_joinid'])) if 'soma_joinid' in data.obs else (path, index)
                    if physical in global_cells:
                        raise ValueError('The same cell appears in several balancing source files')
                    global_cells.add(physical)
                    if totals[i] <= 0:
                        raise ValueError('Empty cells cannot supply donor balancing covariates')
                    values = per_person[donor]
                    values['library'].append(float(totals[i])); values['detected'].append(int(detected[i]))
                    values['mito_status'].append(mito_status)
                    if mito is not None: values['mito'].append(float(mito[i]))
                    values['site'].append(str(unit['site']))
                    values['tissue'].append(str(unit.get('tissue', obs.get('tissue_general', ''))))
                    values['study'].append(str(unit.get('source_study', unit.get('study_id', ''))))
                    values['assay'].append(str(obs.get('assay', unit.get('assay', ''))))
                    values['type'].append(str(obs.get('cell_type', '')))
                    if batch_column is not None and batch_column in data.obs:
                        values['batch'].append(_text(obs[batch_column]))
        finally:
            data.file.close()
    result = []
    for donor, values in sorted(per_person.items()):
        for key in ('site', 'tissue', 'study', 'assay'):
            if len(set(values[key])) != 1:
                raise ValueError('A donor balancing record mixes primary sites/studies/assays')
        n = len(values['library'])
        types, batches = Counter(values['type']), Counter(values['batch'])
        observed_batches = {k: v / n for k, v in batches.items() if k != '__missing__'}
        record = {'donor_id': donor, 'site': values['site'][0], 'tissue': values['tissue'][0],
            'source_study': values['study'][0], 'assay': values['assay'][0], 'query_cells': n,
            'median_library_size': float(np.median(values['library'])),
            'median_detected_genes': float(np.median(values['detected'])),
            'mitochondrial_fraction': float(np.median(values['mito'])) if len(values['mito']) == n else None,
            'mitochondrial_fraction_status': sorted(set(values['mito_status'])),
            'cell_type_proportions': {k: v / n for k, v in sorted(types.items())},
            'batch_proportions': observed_batches,
            'batch_status': 'not_requested_or_unavailable' if not observed_batches else 'observed_source_column',
            'batch_column': batch_column, 'roles_used_to_compute_covariates': False}
        if len(observed_batches) == 1: record['batch_id'] = next(iter(observed_batches))
        result.append(record)
    return result


def _inputs(assigned, covariates):
    assigned, covariates = [dict(r) for r in assigned], [dict(r) for r in covariates]
    validate_donor_roles(assigned)
    members, roles = defaultdict(set), {}
    for row in assigned:
        donor = str(row['donor_id'])
        members[donor].add((str(row['site']), str(row.get('stratum_id', row['site']))))
        roles[donor] = row['split']
    records = {}
    for row in covariates:
        if FORBIDDEN_COVARIATES & set(row):
            raise ValueError('Covariates must not contain membership labels or model/MIA outcomes')
        donor = str(row.get('donor_id', ''))
        if donor in records or donor not in members:
            raise ValueError('Balancing metadata needs one known canonical donor record')
        records[donor] = row
    if set(records) != set(members):
        raise ValueError('Balancing metadata omits donors from the frozen role roster')
    return assigned, sorted(members), records, members, roles


def _proportions(value, name):
    if value in ('', None): return {}
    if isinstance(value, str): value = json.loads(value)
    if not isinstance(value, dict): raise ValueError(name + ' must be a metadata proportion mapping')
    result = {str(k): float(v) for k, v in value.items()}
    if any(not math.isfinite(v) or v < 0 for v in result.values()) or (result and not math.isclose(sum(result.values()), 1., abs_tol=1e-6)):
        raise ValueError(name + ' must contain finite nonnegative proportions summing to one')
    return result


def _design(donors, records):
    import pandas as pd
    values, batch_owners, batch_donors = [], defaultdict(set), set()
    any_mito = any(any(records[d].get(k) is not None for k in QC_ALIASES['mitochondrial_fraction']) for d in donors)
    parsed = {}
    type_levels, batch_levels = set(), set()
    for donor in donors:
        row = records[donor]
        types = _proportions(row.get('cell_type_proportions'), 'cell_type_proportions')
        if not types and row.get('cell_type'): types = {str(row['cell_type']): 1.}
        batches = _proportions(row.get('batch_proportions'), 'batch_proportions')
        if not batches and row.get('batch_id', row.get('batch')) is not None:
            batch = _text(row.get('batch_id', row.get('batch')))
            if batch != '__missing__': batches = {batch: 1.}
        if row.get('batch_is_observed') is False: batches = {}
        for batch in batches:
            batch_owners[batch].add(donor); batch_donors.add(donor)
        parsed[donor] = types, batches
        type_levels.update(types); batch_levels.update(batches)
    for donor in donors:
        row, record = records[donor], {}
        for name in ('median_library_size', 'median_detected_genes', 'mitochondrial_fraction'):
            if name == 'mitochondrial_fraction' and not any_mito: continue
            raw = next((row[k] for k in QC_ALIASES[name] if row.get(k) is not None), None)
            number = float(raw) if raw not in ('', None) else float('nan')
            if name != 'mitochondrial_fraction' and not math.isfinite(number):
                raise ValueError('Actual per-donor raw library/detected-gene medians are required')
            if math.isfinite(number) and (number < 0 or (name == 'mitochondrial_fraction' and number > 1)):
                raise ValueError('Invalid raw QC covariate range')
            record['log1p_' + name if name != 'mitochondrial_fraction' else name] = math.log1p(number) if name != 'mitochondrial_fraction' else number
        for name, fields in {'tissue': ('tissue', 'site'), 'source_study': ('source_study', 'study_id'), 'assay': ('assay',)}.items():
            record[name] = _text(next((row[k] for k in fields if row.get(k) is not None), None))
        types, batches = parsed[donor]
        for level in sorted(type_levels): record['cell_type_fraction:' + level] = types.get(level, 0.)
        for level in sorted(batch_levels): record['observed_batch_fraction:' + level] = batches.get(level, 0.)
        values.append(record)
    frame = pd.DataFrame(values, index=donors)
    categorical = ['tissue', 'source_study', 'assay']
    numeric = [c for c in frame.columns if c not in categorical]
    batch_unique = bool(batch_owners) and all(len(v) == 1 for v in batch_owners.values())
    batch_info = {'status': 'observed_metadata' if batch_owners else 'not_available_no_donor_ID_substitution',
        'observed_donors': len(batch_donors), 'observed_batch_levels': len(batch_owners),
        'each_observed_batch_belongs_to_one_donor': batch_unique,
        'batch_and_donor_effects_separately_identifiable': False if batch_unique else None,
        'identifiability_note': 'Donor and observed batch are confounded; separate effects cannot be identified.' if batch_unique
                               else 'No causal batch effect is estimated by this descriptive diagnostic.'}
    return frame, numeric, categorical, batch_info


def _balance_groups(donors, members, frame, numeric, categorical):
    import pandas as pd
    expanded = pd.get_dummies(frame[categorical], dtype=float)
    expanded = pd.concat([frame[numeric], expanded], axis=1)
    groups = defaultdict(list)
    for i, donor in enumerate(donors): groups[tuple(sorted(members[donor]))].append(i)
    prepared = []
    for signature, indices in sorted(groups.items()):
        x = expanded.iloc[indices].to_numpy(dtype=float)
        for col in range(x.shape[1]):
            missing = ~np.isfinite(x[:, col])
            if missing.any():
                observed = x[~missing, col]
                x[missing, col] = float(np.median(observed)) if observed.size else 0.
        std = x.std(axis=0)
        variable = std > 1e-12
        z = (x[:, variable] - x[:, variable].mean(axis=0)) / std[variable]
        prepared.append({'signature': signature, 'indices': indices, 'x': z,
                         'features': list(expanded.columns[variable])})
    return prepared


def _group_objective(group, role_array):
    z, indices = group['x'], group['indices']
    if not z.shape[1]: return 0.
    return float(sum(np.square(z[[j for j, i in enumerate(indices) if role_array[i] == role]].mean(axis=0)).mean()
                     for role in ROLES) / len(ROLES))


def _smd_table(groups, role_array):
    result = []
    for group in groups:
        z, indices = group['x'], group['indices']
        for col, feature in enumerate(group['features']):
            role_values = {r: z[[j for j, i in enumerate(indices) if role_array[i] == r], col] for r in ROLES}
            for first, second in (('train', 'holdout'), ('shadow_train', 'shadow_holdout')):
                a, b = role_values[first], role_values[second]
                denominator = math.sqrt((float(a.var(ddof=1)) + float(b.var(ddof=1))) / 2) if len(a)>1 and len(b)>1 else 0.
                difference = float(a.mean() - b.mean())
                smd = difference / denominator if denominator > 0 else 0. if abs(difference)<1e-12 else None
                result.append({'memberships': [list(v) for v in group['signature']], 'feature': feature,
                    'comparison': first + '_minus_' + second, 'SMD': smd,
                    'zero_within_role_variance': denominator == 0,
                    'role_means_standardized': {r: float(v.mean()) for r,v in role_values.items()}})
    return result


def balance_roles(assigned, covariates, seed=42):
    """Fixed greedy metadata swaps; preserves each signature's role counts exactly."""
    assigned, donors, records, members, roles = _inputs(assigned, covariates)
    frame, numeric, categorical, batch = _design(donors, records)
    groups = _balance_groups(donors, members, frame, numeric, categorical)
    role_array = [roles[d] for d in donors]
    for group in groups:
        counts = Counter(role_array[i] for i in group['indices'])
        if any(counts[r] < 2 for r in ROLES):
            raise ValueError('Metadata balance requires the predeclared two donors per role within each signature')
    before = _smd_table(groups, role_array)
    initial_counts = [Counter(role_array[i] for i in g['indices']) for g in groups]
    objective = lambda: sum(_group_objective(g, role_array) for g in groups) / len(groups)
    start, trace, swaps = objective(), [], []
    stop_reason = 'no_improving_within_signature_swap'
    for step in range(MAX_BALANCE_STEPS):
        best = None
        for g, group in enumerate(groups):
            z, indices = group['x'], group['indices']
            if not z.shape[1]: continue
            counts = Counter(role_array[i] for i in indices)
            means = {r: z[[j for j,i in enumerate(indices) if role_array[i] == r]].mean(axis=0) for r in ROLES}
            for a,b in itertools.combinations(range(len(indices)), 2):
                i,j = indices[a],indices[b]
                first,second = role_array[i],role_array[j]
                if first == second: continue
                diff = z[b]-z[a]
                new_first,new_second = means[first]+diff/counts[first],means[second]-diff/counts[second]
                delta = float((np.square(new_first).sum()-np.square(means[first]).sum()
                              +np.square(new_second).sum()-np.square(means[second]).sum())
                              / z.shape[1] / len(ROLES) / len(groups))
                tie = _stable([seed, 'metadata-swap', donors[i], donors[j]])
                if delta < -MIN_OBJECTIVE_IMPROVEMENT and (best is None or (delta,tie) < best[:2]):
                    best = delta,tie,i,j
        if best is None: break
        delta,_,i,j = best
        old = [role_array[i],role_array[j]]
        role_array[i],role_array[j] = role_array[j],role_array[i]
        trace.append(objective())
        swaps.append({'donor_pair': [donors[i],donors[j]], 'old_roles': old, 'objective_delta': delta})
    else: stop_reason = 'fixed_maximum_steps_reached_not_a_global_optimum_claim'
    if initial_counts != [Counter(role_array[i] for i in g['indices']) for g in groups]:
        raise ValueError('Metadata balancing changed frozen signature role counts')
    mapping = dict(zip(donors,role_array))
    balanced = [{**row, **_labels(mapping[row['donor_id']])} for row in assigned]
    validate_donor_roles(balanced)
    report = {'policy': BALANCE_POLICY, 'seed': seed, 'maximum_steps': MAX_BALANCE_STEPS,
        'minimum_objective_improvement': MIN_OBJECTIVE_IMPROVEMENT,
        'objective': 'equal-role mean squared standardized covariate means; average variable features and membership signatures',
        'standardization': 'frozen metadata within signature; distinct from model preprocessing',
        'SMD_definition': 'mean difference divided by pooled sample within-role SD; unavailable when separation has zero denominator',
        'initial_objective': start, 'final_objective': objective(), 'objective_trace': trace,
        'swap_count': len(swaps), 'swaps': swaps, 'stop_reason': stop_reason,
        'before_SMD': before, 'after_SMD': _smd_table(groups,role_array),
        'role_counts_preserved': True, 'global_canonical_donor_one_role': True,
        'target_or_metadata_classifier_performance_used_to_choose_seed': False,
        'model_or_MIA_scores_used': False, 'batch_identifiability': batch,
        'assignment_sha256': _stable(sorted(mapping.items())),
        'actual_model_training_executed': False}
    return balanced,report


def _auc(labels, scores):
    """Original-direction AUROC, with average ranks for exact score ties."""
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    positive, negative = int(labels.sum()), int((labels == 0).sum())
    if not positive or not negative: return None
    order = np.argsort(scores, kind='stable')
    ranks = np.empty(len(scores), dtype=float)
    left = 0
    while left < len(scores):
        right = left + 1
        while right < len(scores) and scores[order[right]] == scores[order[left]]: right += 1
        ranks[order[left:right]] = (left + 1 + right) / 2
        left = right
    return float((ranks[labels == 1].sum() - positive * (positive + 1) / 2) / positive / negative)


def _batch_diagnostics(records, previous):
    owners, donors = defaultdict(set), defaultdict(set)
    for donor, row in records.items():
        batches = _proportions(row.get('batch_proportions'), 'batch_proportions')
        if not batches and row.get('batch_id', row.get('batch')) is not None:
            value = _text(row.get('batch_id', row.get('batch')))
            if value != '__missing__': batches = {value: 1.}
        if row.get('batch_is_observed') is False: batches = {}
        for batch, proportion in batches.items():
            if proportion > 0 and batch != '__missing__':
                owners[batch].add(donor); donors[donor].add(batch)
    unique_to_donor = bool(owners) and all(len(v) == 1 for v in owners.values())
    single_per_donor = bool(donors) and all(len(v) == 1 for v in donors.values())
    bijective = unique_to_donor and single_per_donor
    result = dict(previous)
    result.update(observed_batch_donor_bijective=bijective,
        donor_has_multiple_observed_batches=any(len(v) > 1 for v in donors.values()),
        observed_batches_shared_across_donors=any(len(v) > 1 for v in owners.values()),
        batch_structure='unobserved' if not owners else 'one_batch_per_donor_bijective' if bijective
            else 'multiple_batches_nested_within_donors' if unique_to_donor else 'batches_shared_across_donors',
        batch_and_donor_effects_separately_identifiable=False if bijective else None,
        identifiability_note='Actual physical batch metadata are unavailable; donor IDs are not a substitute.' if not owners
            else 'A single unique batch per donor confounds batch with donor in this observed design.' if bijective
            else 'Observed replication/sharing is described; independent batch effects have not been established.')
    return result


def _prediction_metrics(predictions, repeats, seed):
    """Joint donor bootstrap: same draws give site/study tables and macro CIs."""
    if not predictions: raise ValueError('Target predictions are empty')
    y = np.asarray([r['target_member'] for r in predictions], dtype=int)
    scores = np.asarray([r['score'] for r in predictions], dtype=float)
    groups = [('overall_diagnostic', 'all', list(range(len(predictions))))]
    for field, kind in [('site', 'within_site'), ('source_study', 'within_source_study')]:
        levels = defaultdict(list)
        for i, row in enumerate(predictions):
            level = str(row[field]) if kind == 'within_site' else (str(row['site']), str(row[field]))
            levels[level].append(i)
        groups.extend((kind, level, indices) for level,indices in sorted(levels.items()))
    strata = defaultdict(list)
    for i,row in enumerate(predictions):
        strata[str(row['site']), str(row['source_study']), int(row['target_member'])].append(i)
    rng = np.random.default_rng(seed)
    draws = {(kind, level): [] for kind,level,_ in groups}
    macro_draws = {'equal_site_macro': [], 'equal_source_study_macro': []}
    for _ in range(repeats):
        sampled = []
        for indices in strata.values(): sampled.extend(rng.choice(indices, size=len(indices), replace=True).tolist())
        sampled = np.asarray(sampled, dtype=int)
        replicate = {}
        for kind,level,indices in groups:
            selected = sampled[np.isin(sampled, indices)]
            auc = _auc(y[selected], scores[selected])
            if auc is not None:
                draws[kind,level].append(auc); replicate[kind,level] = auc
        for macro,kind in [('equal_site_macro','within_site'), ('equal_source_study_macro','within_source_study')]:
            values = [replicate[k,l] for k,l,_ in groups if k == kind and (k,l) in replicate]
            if values: macro_draws[macro].append(float(np.mean(values)))
    tables = []
    for kind,level,indices in groups:
        selected = np.asarray(indices, dtype=int)
        auc = _auc(y[selected], scores[selected])
        nonmembers, members = int((y[selected] == 0).sum()), int(y[selected].sum())
        values = draws[kind,level]
        label = level if isinstance(level, str) else ' | '.join(level)
        table = {'scope':kind, 'group':label, 'donors':len(indices), 'members':members,
            'nonmembers':nonmembers, 'AUROC':auc,
            'CI_low':float(np.quantile(values,.025)) if values else None,
            'CI_high':float(np.quantile(values,.975)) if values else None,
            'bootstrap_replicates':len(values), 'FPR_resolution':1/nonmembers if nonmembers else None,
            'expected_FP_at_1pct':.01*nonmembers,
            'one_pct_tail_below_one_expected_false_positive':nonmembers < 100,
            'TPR_at_1pct_FPR':None,
            'one_pct_interpretation':'sparse exploratory endpoint; no precision guarantee' if nonmembers<100 else 'finite cohort; CI required, no precision guarantee'}
        if kind == 'within_source_study': table.update(site=level[0], source_study=level[1])
        tables.append(table)
    for macro,kind in [('equal_site_macro','within_site'), ('equal_source_study_macro','within_source_study')]:
        values = [r['AUROC'] for r in tables if r['scope']==kind and r['AUROC'] is not None]
        bootstrap = macro_draws[macro]
        tables.append({'scope':macro,'group':'equal_weight_estimable_groups','groups':len(values),
            'AUROC':float(np.mean(values)) if values else None,
            'CI_low':float(np.quantile(bootstrap,.025)) if bootstrap else None,
            'CI_high':float(np.quantile(bootstrap,.975)) if bootstrap else None,
            'bootstrap_replicates':len(bootstrap), 'primary':macro=='equal_site_macro'})
    return tables


def metadata_baselines(assigned, covariates, seed=42, bootstrap_repeats=1000):
    """Fixed LR/RF fit exclusively on shadow roles; target labels evaluate only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    if not isinstance(bootstrap_repeats, int) or bootstrap_repeats < 1:
        raise ValueError('Declare a positive donor bootstrap count')
    assigned, donors, records, memberships, roles = _inputs(assigned,covariates)
    if any(len({site for site,_ in memberships[d]}) != 1 for d in donors):
        raise ValueError('This metadata baseline requires one selected primary site per canonical donor')
    frame,numeric,categorical,batch = _design(donors,records)
    batch = _batch_diagnostics(records,batch)
    fitting = [i for i,d in enumerate(donors) if roles[d] in {'shadow_train','shadow_holdout'}]
    target = [i for i,d in enumerate(donors) if roles[d] in {'train','holdout'}]
    # The feature dictionary is itself fitted preprocessing: do not let a
    # target-only cell type/batch level alter RF's feature count or fit.
    shadow_frame,numeric,categorical,_ = _design([donors[i] for i in fitting],records)
    ignored_target_only = sorted(set(frame.columns) - set(shadow_frame.columns))
    frame = frame.reindex(columns=shadow_frame.columns, fill_value=0.)
    labels = np.asarray([int(roles[donors[i]] == 'shadow_train') for i in fitting])
    if len(set(labels)) != 2 or not target:
        raise ValueError('Both shadow membership classes and a target evaluation cohort are required')
    definitions = {
        'logistic_C1': LogisticRegression(C=1., penalty='l2', solver='liblinear', max_iter=1000,
                                        random_state=seed, class_weight=None),
        'random_forest_depth3_leaf5': RandomForestClassifier(n_estimators=200,max_depth=3,
            min_samples_leaf=5,random_state=seed,n_jobs=1,class_weight=None),
    }
    models, all_predictions = {},[]
    for name,model in definitions.items():
        transform = ColumnTransformer([
            ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
                                 ('scale',StandardScaler())]),numeric),
            ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical)],
            remainder='drop',sparse_threshold=0.)
        pipeline = Pipeline([('features',transform),('classifier',model)])
        pipeline.fit(frame.iloc[fitting],labels)
        probability = pipeline.predict_proba(frame.iloc[target])[:,list(pipeline.classes_).index(1)]
        predictions = []
        for index,value in zip(target,probability):
            donor = donors[index]
            predictions.append({'model':name,'donor_id':donor,
                'site':next(iter(memberships[donor]))[0], 'tissue':frame.loc[donor,'tissue'],
                'source_study':frame.loc[donor,'source_study'], 'target_member':int(roles[donor]=='train'),
                'score':float(value),'score_direction':'larger_is_member',
                'label_status':'prospective_frozen_role_no_target_FL_training_run'})
        tables = _prediction_metrics(predictions,bootstrap_repeats,seed)
        preprocess = pipeline.named_steps['features']
        models[name] = {'fixed_parameters':model.get_params(), 'feature_columns':list(frame.columns),
            'transformed_feature_names':list(preprocess.get_feature_names_out()),
            'numeric_scaler_fit_mean':preprocess.named_transformers_['numeric'].named_steps['scale'].mean_.tolist(),
            'tables':tables,
            'primary_equal_site_macro':next(r for r in tables if r['scope']=='equal_site_macro'),
            'equal_source_study_macro':next(r for r in tables if r['scope']=='equal_source_study_macro'),
            'overall_diagnostic':next(r for r in tables if r['scope']=='overall_diagnostic')}
        all_predictions.extend(predictions)
    return {'status':'metadata_only_diagnostic_completed_no_model_membership_experiment',
        'seed':seed,'bootstrap_repeats':bootstrap_repeats,'models':models,'predictions':all_predictions,
        'fit_roles':['shadow_train','shadow_holdout'],'evaluation_roles':['train','holdout'],
        'fit_donor_count':len(fitting),'target_donor_count':len(target),
        'validation_donors_excluded':sum(roles[d]=='validation' for d in donors),
        'fit_donor_ids_sha256':_stable([donors[i] for i in fitting]),
        'fit_class_counts':dict(Counter(map(int,labels))),
        'target_class_counts':dict(Counter(int(roles[donors[i]]=='train') for i in target)),
        'fitted_transforms_and_classifiers_use_shadow_only':True,
        'feature_schema_fit_scope':'shadow_only',
        'ignored_target_only_feature_columns':ignored_target_only,
        'target_labels_used_for_fitting_selection_orientation_or_seed':False,
        'direct_donor_alias_candidate_role_filename_features_used':False,
        'categorical_recipe':['tissue','source_study','assay'],
        'numeric_recipe':numeric,'batch_identifiability':batch,
        'actual_read_depth_observed':False,
        'read_depth_status':'Raw library count is a proxy; physical sequencing/read depth was not supplied.',
        'bootstrap_scope':'target canonical donors stratified by site/source study/planned class; classifier and frozen assignment held fixed',
        'metadata_balanced_assignment_uncertainty_included':False,
        'interpretation':['Confidence intervals containing 0.5 do not prove that all confounding is removed.',
            'Metadata predictability diagnoses this frozen assignment, not model leakage or a genetic cause.',
            'Both predeclared models are reported without choosing whichever performs best on target labels.',
            'Overall pooling is diagnostic; equal-site macro and within-study tables are the primary comparisons.']}


def model_score_diagnostics(scores, assigned, covariates, composition_arm='primary', seed=42, bootstrap_repeats=1000):
    """Explicit not-run tables until real donor-level model scores are supplied."""
    assigned,donors,records,memberships,roles = _inputs(assigned,covariates)
    if scores is not None:
        raise ValueError('Model-score diagnostics require the separate frozen donor score/exposure contract; no unverified scores accepted here')
    groups = defaultdict(Counter)
    for donor in donors:
        if roles[donor] not in {'train','holdout'}: continue
        site = next(iter(memberships[donor]))[0]
        study = records[donor].get('source_study',records[donor].get('study_id'))
        groups[site,_text(study)][roles[donor]] += 1
    return {'status':'not_run','composition_arm':composition_arm,
        'tables':[{'site':site,'source_study':study,'target_members':counts['train'],
                   'target_nonmembers':counts['holdout'],'AUROC':None,'CI_low':None,'CI_high':None,
                   'model_signal_after_composition_control':None} for (site,study),counts in sorted(groups.items())],
        'model_training_or_checkpoint_control_executed':False,
        'interpretation':'No actual model scores exist in this diagnostic; no remaining membership signal is asserted.'}
