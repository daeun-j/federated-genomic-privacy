"""Paired full-defense utility contrasts, never spectral-component attribution."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def contrasts(rows,*,repeats=2000,seed=1729):
    groups=defaultdict(dict)
    for row in rows:
        if row['split']!='test' or row['defense'] not in {'none','leakage_filter','advsmooth'}:continue
        phase=row['experiment_id'].split('_')[0]
        key=tuple(str(row.get(k,'')) for k in ('family','backbone','training_protocol','training_donor_fraction','round','tasks','utility_metric'))+(phase,str(row.get('local_epochs',1)))
        identity=row['defense'],str(row['seed'])
        if identity in groups[key]:raise ValueError('Ambiguous utility comparison setting')
        groups[key][identity]=row
    result=[]
    for key,records in sorted(groups.items()):
        for defense in ('leakage_filter','advsmooth'):
            seeds=sorted(s for method,s in records if method==defense)
            if not seeds or any(('none',s) not in records for s in seeds):continue
            pairs=[(records['none',s],records[defense,s]) for s in seeds]
            if any(not a.get('utility_draws_path') or not b.get('utility_draws_path') for a,b in pairs):continue
            arrays=[(np.asarray(json.loads(Path(a['utility_draws_path']).read_text())),
                     np.asarray(json.loads(Path(b['utility_draws_path']).read_text()))) for a,b in pairs]
            if len({len(x) for pair in arrays for x in pair})!=1:raise ValueError('Paired downstream draw counts differ')
            rng=np.random.default_rng(seed);draws=[];n=len(arrays[0][0])
            for _ in range(repeats):
                selected=rng.integers(0,len(pairs),len(pairs));index=int(rng.integers(0,n))
                draws.append(float(np.mean([arrays[i][1][index]-arrays[i][0][index] for i in selected])))
            result.append(dict(zip(('family','backbone','training_protocol','training_donor_fraction','round','tasks','utility_metric','phase','local_epochs'),key),
                defense=defense,utility_defended_minus_none=float(np.mean([float(b['utility'])-float(a['utility']) for a,b in pairs])),
                ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),n_seeds=len(seeds),
                uncertainty='crossed_training_seed_and_shared_heldout_group_draws_conditional_on_fitted_probes',
                spectral_component_independent_effect_established=False))
    return result
