"""Strict condition-level inference and frozen utility-matched DP comparison."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .common import digest, load, save
from .experiments import assess, train_one
from fedgfm_privacy.core.io import read_records, write_records


def _receipt_files(output):
    return {str(p): digest(p) for p in output.rglob('*')
            if p.is_file() and p.name != 'DONE.json' and p.suffix != '.pt'}


def _verify_cache(output, binding):
    marker = output / 'DONE.json'
    if not marker.exists():
        return False
    old = load(marker)
    if old['binding'] != binding:
        raise ValueError('Cached evidence inputs changed; do not reuse it.')
    if any(not Path(p).exists() or digest(p) != expected for p, expected in old['outputs'].items()):
        raise ValueError('Completed evidence outputs changed.')
    return True


def independent_external(config, paths):
    """Recompute external predictions without ever giving the observer membership labels."""
    from fedgfm_privacy.core.external_observer import publish, prepare_queries, score, join_evaluation
    from fedgfm_privacy.core.donor_native_inputs import export_views
    from fedgfm_privacy.core.dp_tuning import check_accounting
    run = Path(config['output'])
    raw = read_records(run / 'attack_scores.csv')
    if (run / 'external_observer/protocol.json').exists():
        join_evaluation(run / 'external_observer', raw, public_bundle=run / 'public_release')
        return
    bundle = run / 'public_release'
    if not bundle.exists():
        publish(run, bundle)
    queries = run / 'observer_owned_queries.jsonl.gz'
    if not queries.exists():
        prepare_queries(config.get('query_manifest', config['manifest']), queries,
                        candidate_ids={r['candidate_id'] for r in raw if r.get('control', 'original') == 'original'})
    kwargs = {}
    if config['adapter'] == 'gefm':
        native = run / 'observer_native_inputs'
        if not (native / 'native_input_summary.json').exists():
            export_views(queries, paths['native_assets_root'], native, models=[config['backbone']])
        kwargs['native_summary'] = native / 'native_input_summary.json'
    score(bundle, queries, run / 'external_observer', device=config['device'], **kwargs)
    join_evaluation(run / 'external_observer', raw, public_bundle=bundle)
    if config['defense'] in ('donor_cdp', 'donor_ldp'):
        check_accounting(config, run)


def report(root,settings,paths):
    """Evaluate all final pairs and bind every frontier to its own utility."""
    import numpy as np
    from .experiments import final_plan
    from .metrics import summarize
    from .attack_audit import fit
    from fedgfm_privacy.core.evidence_export import evidence
    entries=final_plan(root,settings,paths);by_condition=defaultdict(list)
    for entry in entries:
        config=load(entry['config']);run=Path(config['output'])
        if not (run/'completion.json').is_file():
            raise ValueError('Final training is incomplete; run the train stage before report: '+str(run))
    policy=settings['protocol'];seed=policy['final_seeds'][0];endpoint=policy['rounds']
    for entry in entries:by_condition[entry['backbone'],entry['defense']].append(entry)
    output=root/'results';merged_metrics=[];merged_frontier=[];utility_rows=[];accounting=[]
    for (model,defense),pair in sorted(by_condition.items()):
        if {r['cohort'] for r in pair}!={'target','shadow'}:raise ValueError('Incomplete final pair')
        condition=output/'conditions'/model/defense;inputs={};native={};utilities={}
        for entry in pair:
            config=load(entry['config']);train_one(Path(entry['config']))
            split='test' if entry['cohort']=='target' else 'validation'
            value=assess(Path(entry['config']),split=split);utilities[entry['cohort']]=value
            components={t['task']+'_'+t.get('metric','utility'):t['utility'] for t in json.loads(value.get('task_metrics_json','[]'))}
            utility_rows.append(dict(backbone=model,defense=defense,cohort=entry['cohort'],split=split,
                seed=seed,round=endpoint,utility=value['utility'],utility_ci_low=value['utility_ci_low'],
                utility_ci_high=value['utility_ci_high'],checkpoint_sha256=value['checkpoint_sha256'],**components))
            independent_external(config,paths)
            run=Path(config['output']);native[entry['cohort']]=read_records(run/'attack_scores.csv')
            ledger=run/'privacy_ledger.json'
            if ledger.exists():
                accounting.extend(dict(backbone=model,defense=defense,cohort=entry['cohort'],**row) for row in load(ledger))
            for path in [Path(entry['config']),run/'completion.json',run/'attack_scores.csv',
                         run/'external_observer/scores.csv',run/'public_release/public_index.json']:
                inputs[str(path)]=digest(path)
        destination=condition/'evidence'
        if not _verify_cache(condition,inputs):
            if destination.exists():raise FileExistsError('Incomplete evidence is preserved: '+str(destination))
            write_records(condition/'all_plan.csv',pair)
            evidence(condition,destination,repeats=policy['bootstrap_repeats'],protected_observations_only=False,external_endpoint_only=True)
            save(condition/'DONE.json',dict(binding=inputs,outputs=_receipt_files(destination)))
        values=read_records(destination/'raw_target_scores.csv')+read_records(destination/'adaptive_scores.csv')
        if defense=='donor_cdp':
            extra=fit(native,endpoint=endpoint,seed=seed);write_records(condition/'server_audit_scores.csv',extra);values+=extra
        metrics,frontier,arrays=summarize(values,repeats=policy['bootstrap_repeats'],seed=policy['attack_bootstrap_seed'])
        target=utilities['target'];meta=dict(backbone=model,defense=defense,seed=seed,endpoint_round=endpoint,
            modality='GSFM' if model in ('hyenadna-small','hyenadna-medium','hyenadna-large','dnabert2','generator-v2-1.2b') else 'GEFM',
            training_protocol='donor_matched',
            epsilon=policy['final_epsilon'] if defense in ('donor_cdp','donor_ldp') else '',
            target_checkpoint_sha256=target['checkpoint_sha256'],target_test_utility=target['utility'],
            target_test_utility_ci_low=target['utility_ci_low'],target_test_utility_ci_high=target['utility_ci_high'],
            server_access_outside_central_DP_guarantee=defense=='donor_cdp')
        merged_metrics.extend(dict(meta,**row) for row in metrics)
        merged_frontier.extend(dict(meta,**row) for row in frontier)
        np.savez_compressed(condition/'donor_bootstrap.npz',**arrays)
    write_records(output/'attacker_metrics.csv',merged_metrics)
    write_records(output/'frontiers_by_observer.csv',merged_frontier)
    write_records(output/'utility.csv',utility_rows)
    write_records(output/'privacy_accounting.csv',accounting)
    selection=load(root/'DEFENSE_SELECTION.json')
    save(output/'COMPLETE.json',dict(status='all_selected_final_training_jobs_and_evaluations_complete',
        selected_defenses=settings['protocol']['primary_methods'],
        planned_final_jobs=len(entries),selection_origin=selection.get('origin','shadow_development'),
        allele_controls_included=False,public_publication_or_zenodo_deposition_claimed=False,
        outputs={str(p.relative_to(output)):digest(p) for p in output.rglob('*.csv')}))


