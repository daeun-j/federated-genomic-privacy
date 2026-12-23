"""Prespecified shadow-only adaptive attacks and pretrained-loss controls."""
from __future__ import annotations

from collections import defaultdict
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .statistics import donor_scores


def pretrained_delta(rows):
    groups = defaultdict(dict)
    for row in rows:
        if row['attack'] == 'RA' and row.get('control','original') == 'original':
            key = tuple(str(row.get(k,'')) for k in ('seed','candidate_id','cohort','experiment_id','protocol_fingerprint'))
            round_num = int(row['round'])
            if round_num in groups[key]:
                raise ValueError('Repeated pretrained or endpoint observation')
            groups[key][round_num] = row
    result = []
    for values in groups.values():
        if 0 not in values:
            raise ValueError('Pretrained-delta attack requires the same actual query at round zero')
        for round_num, row in values.items():
            if round_num:
                result.append({**row, 'attack':'RA_pretrained_delta',
                    'score':float(row['score']) - float(values[0]['score']),
                    'observation':'global_model_plus_original_pretrained',
                    'interpretation':'pretrained_loss_minus_finetuned_loss_not_LiRA_not_causal_attribution'})
    return result


def adaptive_attack(shadow_rows, target_rows, *, observation='external',
                    estimator='logistic', attacks=None, endpoint_only=False):
    """Fit one attacker per training seed, without reading target labels in fit."""
    if {r.get('cohort') for r in shadow_rows} != {'shadow'} or {r.get('cohort') for r in target_rows} != {'target'}:
        raise ValueError('Adaptive fitting/evaluation cohorts must be explicit')
    if {r['donor_id'] for r in shadow_rows} & {r['donor_id'] for r in target_rows}:
        raise ValueError('Target people must never train the shadow attacker')
    for key in ('backbone','defense','training_protocol','protocol_fingerprint','training_donor_fraction'):
        a, b = {str(r.get(key,'')) for r in shadow_rows}, {str(r.get(key,'')) for r in target_rows}
        if len(a) != 1 or a != b or (key=='protocol_fingerprint' and not next(iter(a))):
            raise ValueError('Defense-aware shadow and target mismatch: ' + key)
    allowed = {'GD','RA','RA_pretrained_delta'}
    if observation == 'server':
        allowed.add('GA')
    elif observation != 'external':
        raise ValueError('Unknown adversary observation scope')
    attacks = set(attacks or allowed)
    if not attacks or not attacks <= allowed:
        raise ValueError('Attack features exceed declared attacker access')
    shadow_rows, target_rows = donor_scores(shadow_rows), donor_scores(target_rows)
    def features(rows):
        groups = defaultdict(dict)
        for row in rows:
            if row['attack'] not in attacks or str(row['round']) == '0':
                continue
            key = str(row['seed']), row['site'], row['donor_id']
            column = row['attack'] + ':r' + str(row['round'])
            if column in groups[key]:
                raise ValueError('Ambiguous repeated donor/channel/round')
            groups[key][column] = row
        return groups
    fit, test = features(shadow_rows), features(target_rows)
    seeds = sorted({k[0] for k in test})
    if set(seeds) != {k[0] for k in fit}:
        raise ValueError('Shadow and target seeds differ')
    result, records, models = [], [], {}
    endpoint = max(int(r['round']) for r in target_rows if str(r['round']).isdigit())
    for seed in seeds:
        left, right = sorted(k for k in fit if k[0]==seed), sorted(k for k in test if k[0]==seed)
        columns = sorted(fit[left[0]])
        if endpoint_only:
            columns = [c for c in columns if c.endswith(':r'+str(endpoint))]
        if not columns or {c.split(':r')[0] for c in columns} != attacks:
            raise ValueError('A required adaptive channel is absent; never impute a missing update')
        expected = set(fit[left[0]])
        if any(set(fit[k]) != expected for k in left) or any(set(test[k]) != expected for k in right):
            raise ValueError('Incomplete donor trajectory/channel coverage')
        matrix = lambda groups, keys:np.asarray([[float(groups[k][c]['score']) for c in columns] for k in keys])
        labels = np.asarray([int(next(iter(fit[k].values()))['member']) for k in left])
        if set(labels) != {0,1}:
            raise ValueError('Shadow attack needs both membership classes')
        if estimator == 'logistic':
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1., class_weight='balanced',
                max_iter=2000, random_state=1729))
            hyper = dict(C=1., class_weight='balanced', max_iter=2000)
        elif estimator == 'random_forest':
            model = RandomForestClassifier(n_estimators=256, max_depth=5, min_samples_leaf=3,
                max_features=1.0, class_weight='balanced_subsample', random_state=1729, n_jobs=1)
            hyper = dict(n_estimators=256, max_depth=5, min_samples_leaf=3, max_features=1.0,
                         class_weight='balanced_subsample')
        else:
            raise ValueError('Only the two preregistered attacker families are supported')
        model.fit(matrix(fit,left), labels)
        probability = model.predict_proba(matrix(test,right))[:,1]
        name = 'adaptive_' + observation + '_' + estimator + ('_endpoint_' if endpoint_only else '_trajectory_') + '_'.join(sorted(attacks))
        for key, value in zip(right, probability):
            meta = next(iter(test[key].values()))
            result.append({**meta, 'attack':name, 'round':'trajectory', 'endpoint_round':endpoint,
                'score':float(value), 'observation':observation, 'candidate_id':'donor:'+key[2],
                'feature_rounds':','.join(map(str,sorted({int(c.split(':r')[-1]) for c in columns}))),
                'source_checkpoint_hashes_json':json.dumps(sorted({test[key][c]['checkpoint_sha256']
                    for c in columns if test[key][c].get('checkpoint_sha256')})),
                'ROC_only_no_operational_threshold':True})
        records.append({'seed':seed, 'attacker':name, 'features':columns, 'hyperparameters':hyper,
            'shadow_member_donors':int(sum(labels)), 'shadow_nonmember_donors':int(sum(labels==0)),
            'fit_donor_ids':sorted({k[2] for k in left}),
            'target_labels_used_for_fit_orientation_selection':False,
            'target_N_not_multiplied_by_seeds':True, 'this_is_not_LiRA':True,
            'attacker_scope':'two fixed defense-aware families; not exhaustive adaptive robustness'})
        models[seed] = model
    return result, records, models


def mixture_rows(rows):
    """Common shadow-fitted probabilities may define a prespecified mixture ROC.

    Original signed raw-channel AUROC remains a separate within-site endpoint.
    """
    if any(not str(r['attack']).startswith(('adaptive_','metadata_')) for r in rows):
        raise ValueError('Do not silently pool incompatible raw site/study scores')
    return [{**r, 'original_site':r['site'], 'site':'ALL_predeclared_mixture'} for r in rows]


def round_endpoint_attacks(shadow,target,*,observation,channels):
    """A separate shadow-fitted endpoint curve, never a future-feature trajectory."""
    for number in sorted({int(r['round']) for r in target if int(r['round'])>0}):
        subset=lambda rows:[r for r in rows if int(r['round'])<=number]
        values,details,models=adaptive_attack(subset(shadow),subset(target),
            observation=observation,estimator='logistic',attacks=channels,endpoint_only=True)
        yield number,values,details,models


def metadata_only(rows,covariates):
    """Fixed clinical/QC/technical negative control; imputation fits shadows only."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.impute import SimpleImputer
    people={r['donor_id']:r for r in rows}
    fit=sorted(d for d,r in people.items() if r['split'] in {'shadow_train','shadow_holdout'})
    test=sorted(d for d,r in people.items() if r['split'] in {'train','holdout'})
    if not fit or not test:
        raise ValueError('Metadata baseline needs separate shadow and final target people')
    def features(donor):
        cov=covariates[donor];row=people[donor]
        result={k:str(row[k]) for k in ('site','source_study','assay','fine_cell_type','physical_batch_id') if row.get(k)}
        for name,value in cov.get('numeric_covariates',{}).items():
            result['numeric:'+name]=np.nan if value is None else float(value)
        for name,value in cov.get('categorical_covariates',{}).items():
            result['category:'+name]=str(value)
        for name,values in cov.get('proportion_covariates',{}).items():
            for level,value in values.items():result['fraction:'+name+':'+level]=float(value)
        return result
    model=make_pipeline(DictVectorizer(sparse=False),
        SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),
        LogisticRegression(C=1.,class_weight='balanced',max_iter=2000,random_state=1729))
    model.fit([features(d) for d in fit],[int(people[d]['split']=='shadow_train') for d in fit])
    scores=model.predict_proba([features(d) for d in test])[:,1]
    result=[]
    for donor,value in zip(test,scores):
        row=people[donor]
        result.append({**{k:row[k] for k in ('donor_id','site','family','member','physical_batch_id') if k in row},
            'backbone':'metadata_only','defense':'no_model','seed':0,'round':0,
            'cohort':'target','attack':'metadata_clinical_QC_batch','experiment_id':'metadata_negative_control',
            'training_protocol':'no_biological_model','candidate_id':'donor:'+donor,'score':float(value)})
    return result,{'fit_donors':fit,'test_donors':test,'target_labels_used_for_fit_or_selection':False,
        'imputation_scaling_and_classifier_fit_on_shadow_only':True,
        'chance_AUROC_does_not_prove_no_unmeasured_confounding':True},model
