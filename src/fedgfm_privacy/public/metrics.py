"""Fixed-direction AUROC and observed-attack maxima with donor bootstrap CIs.

Donors are sampled within membership classes at fixed sample counts. All
attacks use identical donor multiplicities, and each replicate selects its
own maximum. There is no ROC interpolation or point-containment clipping.
"""
from collections import defaultdict
import numpy as np
from fedgfm_privacy.core.statistics import donor_scores


def summarize(rows,repeats=2000,seed=42):
    """Use identical fixed-count donor resamples for every attacker and scope."""
    groups=defaultdict(dict)
    for row in donor_scores(rows):
        if str(row.get('round'))=='0' or row['site']=='ALL_predeclared_mixture':continue
        name=row['attack'] if row['attack'].startswith('adaptive_') else 'native_'+row['attack']
        donor=row['donor_id'];score=float(row['score']);member=int(row['member'])
        if not np.isfinite(score):raise ValueError('Nonfinite attack score')
        if donor in groups[name]:raise ValueError('Duplicate donor/attack/endpoint')
        groups[name][donor]=(member,score)
    if not groups:raise ValueError('No final donor attack scores')
    donors=sorted(next(iter(groups.values())))
    if any(sorted(g)!=donors for g in groups.values()):raise ValueError('Attack panels differ')
    labels=np.array([next(iter(groups.values()))[d][0] for d in donors],dtype=bool)
    if not labels.any() or labels.all():raise ValueError('Both membership classes are required')
    weights=np.zeros((repeats+1,len(donors)),dtype=np.int16);weights[0]=1
    rng=np.random.default_rng(seed)
    for value in (True,False):
        idx=np.flatnonzero(labels==value)
        weights[1:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=repeats)
    names=sorted(groups);arrays=np.empty((2,len(names),repeats+1));metrics=[]
    for i,name in enumerate(names):
        group=groups[name]
        if any(bool(group[d][0])!=labels[j] for j,d in enumerate(donors)):raise ValueError('Membership labels differ')
        scores=np.array([group[d][1] for d in donors]);auc=auroc_draws(scores,labels,weights)
        low,high=np.quantile(auc[1:],[.025,.975]);tpr=tpr_draws(scores,labels,weights)
        row=dict(attack=name,auroc=auc[0],auroc_ci_low=low,auroc_ci_high=high,
            signed_auroc_minus_chance=auc[0]-.5,signed_auroc_minus_chance_ci_low=low-.5,
            signed_auroc_minus_chance_ci_high=high-.5,n_members=int(labels.sum()),n_nonmembers=int((~labels).sum()),
            bootstrap_repeats=repeats,bootstrap_seed=seed,bootstrap_scheme='membership_stratified_donor')
        for k,cap in enumerate((1,5)):
            arrays[k,i]=tpr[cap];lo,hi=np.quantile(tpr[cap][1:],[.025,.975])
            row.update({f'tpr_at_{cap}pct_fpr':tpr[cap][0],f'tpr_at_{cap}pct_fpr_ci_low':lo,f'tpr_at_{cap}pct_fpr_ci_high':hi})
        metrics.append(row)
    scopes={'all_available':list(range(len(names))),
        'server_upload':[i for i,n in enumerate(names) if n=='native_GA' or n.startswith('adaptive_server_')],
        'external':[i for i,n in enumerate(names) if n.startswith('adaptive_external_') or n.startswith('native_') and n!='native_GA'],
        'legacy_external_logistic':[i for i,n in enumerate(names) if n in {f'adaptive_external_logistic_endpoint_{c}' for c in ('GD','RA','GD_RA')}]}
    frontier=[]
    for scope,indices in scopes.items():
        if not indices:continue
        for k,cap in enumerate((1,5)):
            maxima=arrays[k,indices].max(axis=0);lo,hi=np.quantile(maxima[1:],[.025,.975])
            frontier.append(dict(observer_scope=scope,fpr_cap_percent=cap,maximum_tpr_percent=100*maxima[0],
                ci_low=100*lo,ci_high=100*hi,n_attacker_variants=len(indices),
                maximizing_attacks=';'.join(names[i] for i in indices if arrays[k,i,0]==maxima[0]),
                bootstrap_repeats=repeats,bootstrap_seed=seed,bootstrap_scheme='membership_stratified_donor',
                CI_method='percentile 2.5/97.5; maximize again inside every replicate; no clipping',
                fpr_rule='empirical FPR <= cap; whole ties; no interpolation'))
    return metrics,frontier,dict(attack_names=np.array(names),tpr=arrays,donor_weights=weights,donor_ids=np.array(donors))

def tpr_draws(scores, members, weights):
    order = np.argsort(-scores, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    positive = members[order]
    tp = np.cumsum(weights[:, order] * positive, axis=1)[:, ends]
    fp = np.cumsum(weights[:, order] * ~positive, axis=1)[:, ends]
    assert (tp[:, -1] > 0).all() and (fp[:, -1] > 0).all()
    return {cap: np.where(fp * 100 <= cap * fp[:, -1, None], tp, 0).max(axis=1) / tp[:, -1]
            for cap in (1, 5)}

def auroc_draws(scores, members, weights):
    """Weighted Mann--Whitney AUROC, retaining ties and fixed direction."""
    order = np.argsort(scores, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    positive = weights[:, order] * members[order]
    negative = weights[:, order] * ~members[order]
    p = np.diff(np.c_[np.zeros(len(weights)), np.cumsum(positive, axis=1)[:, ends]], axis=1)
    n = np.diff(np.c_[np.zeros(len(weights)), np.cumsum(negative, axis=1)[:, ends]], axis=1)
    before = np.cumsum(n, axis=1) - n
    return (p * (before + .5 * n)).sum(axis=1) / (p.sum(axis=1) * n.sum(axis=1))
