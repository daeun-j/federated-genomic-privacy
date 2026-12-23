"""Prespecified none-only A/B/C exposure control; never a pure causal estimate."""
from collections import defaultdict
import copy
import json
from pathlib import Path

import numpy as np

from .defense_tuning import stable
from .io import read_records,write_records,write_json,sha256


def validate_policy(policy):
    expected={'rounds':50,'local_epochs':4,'reference_rounds':[50,200],
              'reference_local_epochs':1,'defense':'none'}
    if policy!=expected:raise ValueError('Unsupported exposure control; preregister a new design before changing arms')


def reference_config(config):
    value=copy.deepcopy(config)
    value['local_epochs']=config['exposure_control_settings']['reference_local_epochs']
    value['rounds']=config['planned_training_rounds']
    return value


def require_trial(config):
    policy=config['exposure_control_settings'];validate_policy(policy)
    filename=Path(config['exposure_config_file']);plan=Path(config['exposure_plan_file'])
    frozen=json.loads((plan.parent/'frozen_protocol.json').read_text())['paths_and_settings']
    matches=[r for r in read_records(plan) if r['config']==str(filename)]
    if (policy!=frozen['exposure_control'] or config['expected_exposure_control_sha256']!=stable(policy)
            or config['expected_exposure_implementation_sha256']!=sha256(__file__)
            or len(matches)!=1 or sha256(filename)!=matches[0]['sha256'] or json.loads(filename.read_text())!=config
            or config.get('cohort')!=matches[0]['cohort'] or config['seed'] not in frozen['seeds']
            or (frozen['review_models']!=['all'] and config['backbone'] not in frozen['review_models']) or config['defense']!='none'
            or config['defense_kwargs'] or config['rounds']!=50 or config['local_epochs']!=4
            or config['training_protocol']!='site_fedavg' or config['local_training_unit']!='site'):
        raise ValueError('Exposure-control run differs from its frozen none-only protocol')
    if (sha256(config['manifest'])!=sha256(config['native_source_manifest'])
            or sha256(config['query_manifest'])!=config['tuning_source_query_sha256']):
        raise ValueError('Exposure control must keep the original full donor/query cohort')


def arm_for(row):
    number=row.get('endpoint_round') or row.get('round')
    if str(number) not in {'50','200'}:return None
    name=str(row['experiment_id'])
    if name.startswith('main_'):return 'A' if int(number)==50 else 'C'
    if name.startswith('exposure_') and int(number)==50:return 'B'
    return None


def privacy_contrasts(raw,adaptive,*,repeats):
    from .analysis import paired_metrics
    result=[];round_result=[]
    keys=('family','backbone','defense','attack','site','observation')
    for source,records in [('raw_signed_channels',raw),('round_shadow_LR_endpoint',adaptive)]:
        groups=defaultdict(list)
        for row in records:
            if row.get('training_protocol')!='site_fedavg' or str(row.get('training_donor_fraction',1)) not in {'1','1.0'}:continue
            arm=arm_for(row)
            if arm is not None:groups[tuple(str(row.get(k,'')) for k in keys)].append({**row,'exposure_arm':arm})
        for key,rows in sorted(groups.items()):
            meta=dict(zip(keys,key));available={r['exposure_arm'] for r in rows}
            if {'A','C'}<=available:
                round_result.extend({**meta,'source':source,'contrast':'200rounds_minus_50rounds',**r}
                    for r in paired_metrics(rows,{'exposure_arm':'A'},{'exposure_arm':'C'},repeats=repeats))
            if meta['defense']!='none':continue
            if not {'A','B','C'}<=available:raise ValueError('A/B/C privacy contrast lacks a complete arm')
            for left,right in [('A','B'),('B','C'),('A','C')]:
                result.extend({**meta,'source':source,'contrast':right+'_minus_'+left,
                    'A':'50rounds_1epoch','B':'50rounds_4epochs','C':'200rounds_1epoch',**r}
                    for r in paired_metrics(rows,{'exposure_arm':left},{'exposure_arm':right},repeats=repeats))
    if not result:raise ValueError('No actual complete A/B/C privacy evidence')
    return result,round_result


def utility_contrasts(records,*,repeats):
    result=[];groups=defaultdict(dict)
    keys=('family','backbone','tasks','utility_metric','split')
    for row in records:
        if row.get('defense')!='none' or row.get('training_protocol')!='site_fedavg':continue
        if str(row.get('training_donor_fraction',1)) not in {'1','1.0'}:continue
        arm=arm_for(row)
        if arm is None:continue
        key=tuple(str(row.get(k,'')) for k in keys);identity=arm,str(row['seed'])
        if identity in groups[key]:raise ValueError('Ambiguous exposure-control utility setting')
        groups[key][identity]=row
    for key,people in groups.items():
        seeds=sorted({s for a,s in people})
        if any((a,s) not in people for a in 'ABC' for s in seeds):raise ValueError('Incomplete A/B/C utility seed coverage')
        for left,right in [('A','B'),('B','C'),('A','C')]:
            pairs=[(people[left,s],people[right,s]) for s in seeds]
            if any(a['utility_input_sha256']!=b['utility_input_sha256'] for a,b in pairs):
                raise ValueError('Exposure utility cohorts differ')
            arrays=[(np.asarray(json.loads(Path(a['utility_draws_path']).read_text())),
                     np.asarray(json.loads(Path(b['utility_draws_path']).read_text()))) for a,b in pairs]
            sizes={len(x) for pair in arrays for x in pair}
            if len(sizes)!=1 or next(iter(sizes))<repeats:raise ValueError('Missing synchronized exposure utility draws')
            rng=np.random.default_rng(1729);draws=[]
            for _ in range(repeats):
                index=int(rng.integers(0,next(iter(sizes))));chosen=rng.integers(0,len(pairs),len(pairs))
                draws.append(float(np.mean([arrays[i][1][index]-arrays[i][0][index] for i in chosen])))
            result.append({**dict(zip(keys,key)),'contrast':right+'_minus_'+left,
                'utility_difference':float(np.mean([float(b['utility'])-float(a['utility']) for a,b in pairs])),
                'ci_low':float(np.quantile(draws,.025)),'ci_high':float(np.quantile(draws,.975)),
                'n_seeds':len(seeds),'not_a_pure_causal_exposure_effect':True})
    if not result:raise ValueError('No actual complete A/B/C downstream utility evidence')
    return result


def report(plan_root,evidence,utilities,output,*,repeats=2000):
    from .protocol import fingerprint
    root,evidence,utilities,output=map(Path,(plan_root,evidence,utilities,output))
    if output.exists():raise FileExistsError('Use a fresh exposure-control report folder')
    audits=[];losses=[];coverage=defaultdict(set);expected_scores={};checkpoints={};fingerprints=set()
    for phase in ('main','shadow','exposure'):
        for entry in read_records(root/(phase+'_plan.csv')):
            config=json.loads(Path(entry['config']).read_text())
            if config['defense']!='none':continue
            run=Path(config['output']);actual=json.loads((run/'run_config.json').read_text())
            if (json.loads((run/'completion.json').read_text()).get('status')!='complete'
                    or fingerprint(config)!=fingerprint(actual) or actual.get('cohort')!=entry['cohort']
                    or actual.get('study_profile')!='donor_membership_v4' or actual.get('adapter') not in {'gsfm','gefm'}):
                raise ValueError('Exposure comparison lacks its completed matched target/shadow run')
            score_digest=sha256(run/'attack_scores.csv');expected_scores[entry['config']]=score_digest
            fingerprints.add(actual['protocol_fingerprint'])
            if phase=='exposure':require_trial(config)
            for row in read_records(run/'attack_scores.csv'):
                if row['attack']!='RA':continue
                arm=arm_for(row)
                if arm is None:continue
                expected=(50 if arm=='A' else 200) if int(row['member']) else 0
                count=int(row['actual_candidate_exposures_at_round'])
                if count!=expected:raise ValueError('Actual window/probe exposures do not match A/B/C design')
                coverage[config['backbone'],entry['cohort'],str(config['seed'])].add(arm)
                audits.append({**row,'exposure_arm':arm,'expected_exposures':expected,'actual_exposures':count,
                    'source_score_sha256':score_digest})
                if entry['cohort']=='target':
                    key=config['backbone'],str(config['seed']),arm
                    if key not in checkpoints:checkpoints[key]=sha256(run/f'checkpoint_{int(row["round"]):04d}.pt')
            for row in read_records(run/'round_metrics.csv'):
                arm=arm_for({**row,'experiment_id':config['experiment_id']})
                if arm:losses.append({**row,'exposure_arm':arm,'backbone':config['backbone'],
                    'seed':config['seed'],'cohort':entry['cohort'],'local_epochs':config['local_epochs']})
    settings=json.loads((root/'frozen_protocol.json').read_text())['paths_and_settings']
    for model in settings['review_models']:
        for cohort in ('target','shadow'):
            for seed in settings['seeds']:
                if coverage[model,cohort,str(seed)]!=set('ABC'):raise ValueError('Missing A/B/C model/cohort/seed exposure coverage')
    registry={r['config']:r.get('score_sha256') for r in read_records(evidence/'run_evidence_registry.csv')}
    if any(registry.get(path)!=digest for path,digest in expected_scores.items()):
        raise ValueError('Exposure evidence comes from different runs or score versions')
    raw=read_records(evidence/'raw_target_scores.csv');adaptive=read_records(evidence/'round_adaptive_scores.csv')
    for row in raw+adaptive:
        if row.get('defense')=='none' and arm_for(row) and row['protocol_fingerprint'] not in fingerprints:
            raise ValueError('Exposure score protocol differs from its actual source runs')
    contrasts,rounds=privacy_contrasts(raw,adaptive,repeats=repeats)
    utility_rows=read_records(utilities/'utility_all.csv')
    for row in utility_rows:
        if row.get('defense')!='none' or row.get('training_protocol')!='site_fedavg' or not arm_for(row):continue
        expected=checkpoints.get((row['backbone'],str(row['seed']),arm_for(row)))
        if expected is None or row.get('checkpoint_sha256')!=expected:
            raise ValueError('Exposure utility comes from a different checkpoint')
    utility=utility_contrasts(utility_rows,repeats=repeats)
    write_records(output/'actual_unit_exposures.csv',audits)
    write_records(output/'native_loss_curves.csv',losses)
    write_records(output/'ABC_paired_privacy_CI.csv',contrasts)
    write_records(output/'round_200_minus_50_paired_privacy_CI.csv',rounds)
    write_records(output/'ABC_paired_utility_CI.csv',utility)
    write_json(output/'STATUS.json',{'status':'actual_A_B_C_exposures_verified','extra_training_runs':len(settings['review_models'])*2*len(settings['seeds']),
        'no_target_based_parameter_selection':True,'not_a_pure_causal_exposure_effect':True,
        'limitations':['local optimization path and optimizer-reset frequency also change',
            'equal counts do not guarantee equal computation, utility or gradients',
            'none-only control does not establish defense-specific or same-epsilon DP effects']})
