"""Independent donor utility roles and fixed, donor-weighted cell-type probes."""
from __future__ import annotations

from collections import defaultdict
import numpy as np


def validate_manifest(rows, membership):
    if not rows or len({r['family'] for r in rows})!=1:
        raise ValueError('Supply a nonempty single-family utility manifest')
    if len({r['candidate_id'] for r in rows})!=len(rows):raise ValueError('Utility candidates are not unique')
    family=rows[0]['family'];roles={};pools={};tasks=defaultdict(lambda:defaultdict(set))
    private={r['donor_id']:r['split'] for r in membership}
    for row in rows:
        split=row['evaluation_split'];group=str(row['group_id'])
        if split not in {'train','validation','test'} or not str(row['label']).strip():
            raise ValueError('Utility needs real labels and three explicit roles')
        if group in roles and roles[group]!=split:
            raise ValueError('Utility dependence group crosses fit/validation/test roles')
        roles[group]=split;tasks[row['task']][split].add(str(row['label']))
        if family=='GEFM':
            if row.get('donor_id')!=group or private.get(group)!='validation':
                raise ValueError('GEFM utility may use only independently assigned membership-reserve donors')
            if len(row.get('cell_indices',[]))!=1:
                raise ValueError('Utility classification needs individually labelled cells')
            pool=row.get('physical_batch_id')
            if not pool or pool in pools and pools[pool]!=split:
                raise ValueError('Utility needs observed pool-disjoint fit/validation/test roles')
            pools[pool]=split
    for task,parts in tasks.items():
        if set(parts)!={'train','validation','test'} or len(parts['train'])<2:
            raise ValueError('Every utility task needs labelled fit/validation/test partitions')
        if parts['train']!=parts['validation'] or parts['train']!=parts['test']:
            raise ValueError('Utility classes must be fixed and covered in all three roles')
        if family=='GSFM' and any(sum(r['task']==task and r['evaluation_split']==split
            and str(r['label'])==label for r in rows)<100 for split,labels in parts.items() for label in labels):
            raise ValueError('GSFM utility needs at least 100 labelled records per task/class/role with dependence groups preserved')
    return {'family':family,'records':len(rows),'group_counts':{
        role:sum(v==role for v in roles.values()) for role in ('train','validation','test')},
        'role_disjoint':True,'target_privacy_donors_used':False}


def fit_probe(data):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    donors=data['train_groups'].astype(str);labels=data['train_y'].astype(str)
    # Every fit donor/type receives equal weight, irrespective of cell recovery.
    counts=defaultdict(int)
    for donor,label in zip(donors,labels):counts[donor,label]+=1
    weights=np.asarray([1/counts[d,y] for d,y in zip(donors,labels)])
    weights*=len(weights)/weights.sum()
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000,random_state=1729))
    model.fit(data['train_x'],labels,standardscaler__sample_weight=weights,
              logisticregression__sample_weight=weights)
    return model


def donor_metrics(labels,predicted,donors):
    from sklearn.metrics import f1_score
    labels=np.asarray(labels).astype(str);predicted=np.asarray(predicted).astype(str)
    donors=np.asarray(donors).astype(str);scores=[]
    for donor in sorted(set(donors)):
        chosen=donors==donor
        scores.append(float(np.mean([(predicted[chosen & (labels==label)]==label).mean()
            for label in sorted(set(labels[chosen]))])))
    _,inverse,counts=np.unique(donors,return_inverse=True,return_counts=True)
    weights=1/counts[inverse]
    return {'utility':float(np.mean(scores)),
        'macro_f1':float(f1_score(labels,predicted,average='macro',sample_weight=weights,zero_division=0)),
        'evaluation_donors':len(set(donors)),
        'utility_metric':'donor_equal_balanced_accuracy'}


def evaluate_probe(data):
    if set(data['train_groups'].astype(str)) & set(data['eval_groups'].astype(str)):
        raise ValueError('Probe-fit and evaluation donors overlap')
    model=fit_probe(data)
    return donor_metrics(data['eval_y'],model.predict(data['eval_x']),data['eval_groups'])


def probe_draws(data,*,repeats,seed,metric='utility'):
    if metric not in {'utility','macro_f1'}:raise ValueError('Unknown donor utility metric')
    rng=np.random.default_rng(seed);model=fit_probe(data)
    predicted=model.predict(data['eval_x']);donors=data['eval_groups'].astype(str)
    groups=data['eval_pools'].astype(str) if 'eval_pools' in data else donors
    draws=[]
    for _ in range(repeats):
        selected=[];new_donors=[]
        for draw,pool in enumerate(rng.choice(sorted(set(groups)),len(set(groups)),replace=True)):
            people=sorted(set(donors[groups==pool]))
            for copy,donor in enumerate(rng.choice(people,len(people),replace=True)):
                indices=np.flatnonzero((groups==pool)&(donors==donor))
                selected.extend(indices);new_donors.extend([f'{draw}:{copy}']*len(indices))
        draws.append(donor_metrics(data['eval_y'][selected],predicted[selected],new_donors)[metric])
    return draws
