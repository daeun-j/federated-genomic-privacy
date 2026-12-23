"""Validation-selected donor-DP comparisons using the revised ROC endpoints."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from .io import read_records,write_records,write_json
from .analysis import paired_metrics


def compare(utilities,evidence,output,*,repeats=2000):
    utilities,evidence,output=Path(utilities),Path(evidence),Path(output)
    scores=read_records(evidence/'adaptive_scores.csv')
    test={r['config_id']:r for r in read_records(utilities/'utility_all.csv') if r['split']=='test'}
    by_config=defaultdict(list)
    for row in scores:
        if row['site']=='ALL_predeclared_mixture' and row['observation']=='external' and '_trajectory_' in row['attack']:
            by_config[f"{row['experiment_id']}:{row['backbone']}:s{row['seed']}"].append(row)
            by_config[f"{row['experiment_id']}:{row['backbone']}:s{row['seed']}:r{row['endpoint_round']}"].append(row)
    comparisons=defaultdict(list);gaps=[];selected_pairs=[]
    for filename in sorted(utilities.glob('utility_matches_*.csv')):
        for pair in read_records(filename):
            if pair['status']!='matched':
                gaps.append({**pair,'reason':'no_validation_utility_match_no_superiority_claim'});continue
            left,right=pair['target_config'],pair['matched_config']
            if left not in test or right not in test or not by_config[left] or not by_config[right]:
                gaps.append({**pair,'reason':'missing_actual_test_utility_or_matched_adaptive_scores'});continue
            a,b=by_config[left],by_config[right]
            selected_pairs.append({**pair,'proposed_test_utility':test[left]['utility'],
                'DP_test_utility':test[right]['utility'],
                'test_utility_difference':float(test[right]['utility'])-float(test[left]['utility'])})
            for attack in sorted({r['attack'] for r in a}&{r['attack'] for r in b}):
                key=(pair['family'],pair['backbone'],pair['dp_mode'],left.rsplit(':s',1)[0],attack)
                comparisons[key].append((pair,test[left],test[right],
                    [r for r in a if r['attack']==attack],[r for r in b if r['attack']==attack]))
    result=[]
    for key,values in sorted(comparisons.items()):
        rows=[dict(row,experiment_id=arm) for _,_,_,a,b in values
              for arm,records in [('proposed',a),('DP',b)] for row in records]
        utility_ci={}
        if all(a.get('utility_draws_path') and b.get('utility_draws_path') for _,a,b,_,_ in values):
            pairs=[(np.asarray(json.loads(Path(a['utility_draws_path']).read_text())),
                    np.asarray(json.loads(Path(b['utility_draws_path']).read_text()))) for _,a,b,_,_ in values]
            n={len(v) for pair in pairs for v in pair}
            if len(n)!=1:raise ValueError('Matched utility draw counts differ')
            rng=np.random.default_rng(1729);draws=[]
            for _ in range(repeats):
                index=int(rng.integers(0,next(iter(n))));chosen=rng.integers(0,len(pairs),len(pairs))
                draws.append(float(np.mean([pairs[i][1][index]-pairs[i][0][index] for i in chosen])))
            utility_ci={'test_utility_difference_ci_low':float(np.quantile(draws,.025)),
                        'test_utility_difference_ci_high':float(np.quantile(draws,.975))}
        for metric in paired_metrics(rows,{'experiment_id':'proposed'},{'experiment_id':'DP'},repeats=repeats):
            result.append({'family':key[0],'backbone':key[1],'DP_mode':key[2],
                'target_setting':key[3],'attack':key[4],**metric,**utility_ci,
                'test_utility_DP_minus_proposed':sum(float(b['utility'])-float(a['utility']) for _,a,b,_,_ in values)/len(values),
                'match_selected_on_validation_only':True,
                'positive_privacy_difference':'DP_higher_empirical_attack_exposure_not_formal_DP_dominance',
                'selection_uncertainty':'conditional_on_frozen_validation_matching_and_shadow_attackers',
                'test_utility_equivalence_not_proved_by_validation_matching':True})
    write_records(output/'paired_privacy_CI_5pct_1pct_AUROC.csv',result)
    write_records(output/'validation_selected_DP_pairs.csv',selected_pairs)
    write_records(output/'unmatched_or_missing.csv',gaps)
    write_json(output/'comparison_status.json',{'matched_comparison_rows':len(result),
        'unmatched_or_missing_rows':len(gaps),'DP_protects_declared_donor_neighbor_and_release_only':True,
        'server_raw_upload_attack_not_compared_to_central_DP_external_guarantee':True,
        'no_claim_of_formal_privacy_for_LeakageFilter_or_AdvSmooth':True})
    return result
