#!/usr/bin/env python3
"""Revised all-model study:5%primary,1%secondary, actual donor exposure required."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
from fedgfm_privacy.core.io import read_records,write_records,write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['configure','native-export','preflight','plan','run','pretrained','model-tune','tune','dp-tune',
        'external','evidence','metadata','controls','representations','utility','compare','exposure-report','status'])
    p.add_argument('--paths',default=str(REPO/'configs/paths_template.json'))
    p.add_argument('--models',nargs='+',help='Backbone names; omitted means the eight active configured backbones')
    p.add_argument('--phase',choices=['main','shadow','size','dp','dp_shadow','exposure'],default='main')
    p.add_argument('--num-shards',type=int,default=1);p.add_argument('--shard-index',type=int,default=0)
    p.add_argument('--limit',type=int);p.add_argument('--output')
    p.add_argument('--evidence',help='Previously frozen v4 evidence folder for utility-matched comparison')
    p.add_argument('--plan-root',type=Path,help='Separate representative/extension immutable plan directory')
    p.add_argument('--gsfm-utility');p.add_argument('--gefm-utility')
    args=p.parse_args()
    paths=json.loads(Path(args.paths).read_text());work=Path(paths['work_root']).resolve();plan=work/'plan'
    if args.plan_root:plan=args.plan_root.resolve()
    from fedgfm_privacy.core.model_configuration import configure,make_plan
    def selected_configs():
        active={json.loads((REPO/'configs/backbones'/(name+'.json')).read_text())['backbone'] for name in paths['models']}
        return [path for path in sorted((work/'model_configs').glob('*.json'))
                if json.loads(path.read_text())['backbone'] in active
                and (not args.models or json.loads(path.read_text())['backbone'] in args.models)]
    if args.stage=='configure':
        configure(paths,REPO,args.models);return
    if args.stage=='native-export':
        from fedgfm_privacy.core.donor_native_inputs import export_views
        models=[json.loads(path.read_text())['backbone'] for path in selected_configs()
                if json.loads(path.read_text())['adapter']=='gefm']
        if not models:raise ValueError('No actual configured GEFM raw cohort')
        if paths.get('per_model_native_inputs'):
            from fedgfm_privacy.core.frozen_native_view import FrozenNativeView
            for model in models:
                output=work/'data/gefm/native_inputs'/model
                if (output/'native_input_summary.json').exists():
                    FrozenNativeView(output/'native_input_summary.json',model,assets_root=paths['native_assets_root'],
                        raw_manifest_path=work/'data/gefm/candidates.jsonl.gz')
                else:export_views(work/'data/gefm/candidates.jsonl.gz',paths['native_assets_root'],output,models=[model])
        else:
            export_views(work/'data/gefm/candidates.jsonl.gz',paths['native_assets_root'],
                work/'data/gefm/native_inputs',models=models)
        configure(paths,REPO,args.models);return
    if args.stage=='preflight':
        from fedgfm_privacy.core.native_preflight import native_preflight
        for path in selected_configs():
            config=json.loads(path.read_text())
            native_preflight(config,config['native_preflight_file'])
            print('[native forward/backward passed]',config['backbone'],flush=True)
        return
    if args.stage=='plan':
        selected=selected_configs()
        if not selected:raise ValueError('Configure at least one actual model/dataset first')
        make_plan(paths,plan,selected);return
    if args.stage=='run':
        if args.num_shards<1 or not 0<=args.shard_index<args.num_shards:
            raise ValueError('Invalid independent run shard')
        entries=[r for r in read_records(plan/(args.phase+'_plan.csv'))
                 if not args.models or r['backbone'] in args.models]
        entries=[r for i,r in enumerate(entries) if i%args.num_shards==args.shard_index]
        if args.limit is not None:entries=entries[:args.limit]
        for row in entries:
            config=json.loads(Path(row['config']).read_text());run=Path(config['output'])
            if (run/'completion.json').exists():
                saved=json.loads((run/'run_config.json').read_text())
                from fedgfm_privacy.core.protocol import fingerprint,verify_inputs
                verify_inputs(config)
                if fingerprint(config)!=fingerprint(saved):raise ValueError('Completed run does not match frozen plan')
                continue
            subprocess.run([sys.executable,'-m','fedgfm_privacy.core.cli','train',
                '--config',row['config'],'--cohort',row['cohort']],check=True,
                env=__import__('os').environ|{'PYTHONPATH':str(REPO/'src')})
        return
    if args.stage=='pretrained':
        from fedgfm_privacy.core.review_workflow import export_pretrained
        from fedgfm_privacy.core.native_preflight import require_native_preflight
        if paths.get('defense_search_required'):
            from fedgfm_privacy.core.defense_tuning import original_entries
            entries=original_entries([json.loads(p.read_text()) for p in selected_configs()],paths['seeds'],
                work/'pretrained_configs')
        else:
            entries=[r for r in read_records(plan/'main_plan.csv') if r['defense']=='none'
                     and (not args.models or r['backbone'] in args.models)]
        for row in entries:require_native_preflight(json.loads(Path(row['config']).read_text()))
        export_pretrained(entries,args.output or work/'pretrained_only',repeats=paths['bootstrap_repeats']);return
    if args.stage=='tune':
        if not paths.get('defense_search_required'):raise ValueError('Enable the frozen auxiliary search policy first')
        if args.limit is not None:raise ValueError('A partial tuning search cannot be silently promoted to a selection')
        from fedgfm_privacy.core.defense_tuning import search
        search(paths,selected_configs());return
    if args.stage=='model-tune':
        if not paths.get('model_search_required'):raise ValueError('Enable model-specific LR search first')
        if args.limit is not None:raise ValueError('A partial LR search cannot be promoted to a selection')
        from fedgfm_privacy.core.model_tuning import search
        search(paths,selected_configs());return
    if args.stage=='dp-tune':
        if not paths.get('dp_search_required'):raise ValueError('Enable auxiliary DP tuning first')
        if args.limit is not None:raise ValueError('Partial DP tuning cannot be promoted to a frozen selection')
        from fedgfm_privacy.core.dp_tuning import search
        search(paths,selected_configs());return
    if args.stage=='evidence':
        from fedgfm_privacy.core.evidence_export import evidence
        evidence(plan,args.output or work/'evidence',repeats=paths['bootstrap_repeats']);return
    if args.stage=='external':
        from fedgfm_privacy.core.external_observer import publish,prepare_queries
        from fedgfm_privacy.core.donor_native_inputs import export_views
        entries=[r for r in read_records(plan/'all_plan.csv')
                 if not args.models or r['backbone'] in args.models]
        if args.limit is not None:entries=entries[:args.limit]
        for entry in entries:
            config=json.loads(Path(entry['config']).read_text());run=Path(config['output'])
            if not (run/'completion.json').exists():continue
            if (run/'external_observer/protocol.json').exists():continue
            bundle=run/'public_release'
            if not bundle.exists():publish(run,bundle)
            queries=run/'observer_owned_queries.jsonl.gz'
            if not queries.exists():
                candidates={r['candidate_id'] for r in read_records(run/'attack_scores.csv')
                            if r.get('control','original')=='original'}
                prepare_queries(config.get('query_manifest',config['manifest']),queries,candidate_ids=candidates)
            command=[sys.executable,str(REPO/'scripts/external_observer.py'),'score',
                '--bundle',str(bundle),'--queries',str(queries),'--output',str(run/'external_observer'),
                '--device',paths['device']]
            if config['adapter']=='gefm':
                native=run/'observer_native_inputs';summary=native/'native_input_summary.json'
                if not summary.exists():export_views(queries,paths['native_assets_root'],native,models=[config['backbone']])
                command.extend(['--native-summary',str(summary)])
            subprocess.run(command,check=True)
        return
    if args.stage=='metadata':
        import joblib
        from fedgfm_privacy.core.adaptive_attacks import metadata_only,mixture_rows
        from fedgfm_privacy.core.statistics import evaluate_groups
        source=Path(paths['data_root'])/paths['arms']['GEFM']/'actual_source_covariates.jsonl'
        rows=read_records(work/'data/gefm/candidates.jsonl.gz')
        scores,report,model=metadata_only(rows,{r['donor_id']:r for r in read_records(source)})
        output=Path(args.output or work/'metadata_control');output.mkdir(parents=True,exist_ok=True)
        write_records(output/'scores.csv',scores)
        write_records(output/'metrics_CI.csv',evaluate_groups(scores,repeats=paths['bootstrap_repeats']))
        write_records(output/'mixture_metrics_CI.csv',evaluate_groups(mixture_rows(scores),repeats=paths['bootstrap_repeats']))
        write_json(output/'protocol.json',report);joblib.dump(model,output/'attacker.joblib');return
    if args.stage in {'controls','representations','utility'}:
        from fedgfm_privacy.core.postprocess import postprocess
        utility={k:v for k,v in [('GSFM',args.gsfm_utility),('GEFM',args.gefm_utility)] if v}
        if args.stage=='utility' and not utility:
            raise ValueError('Supply actual independent labelled downstream manifests; one-cell-type ARI is not utility')
        postprocess(plan/'runs',args.output or work/args.stage,utility_manifests=utility,
            controls=args.stage=='controls',representations=args.stage=='representations',adaptive=False,
            repeats=paths['bootstrap_repeats'],resume=True,
            utility_tolerances=paths['utility_tolerance']);return
    if args.stage=='compare':
        from fedgfm_privacy.core.utility_matching import compare
        compare(work/'utility',Path(args.evidence or work/'evidence'),args.output or work/'utility_matched_comparison',
                repeats=paths['bootstrap_repeats']);return
    if args.stage=='exposure-report':
        from fedgfm_privacy.core.exposure_control import report
        report(plan,Path(args.evidence or work/'evidence_after_exposure'),work/'utility',
            args.output or work/'exposure_comparison',repeats=paths['bootstrap_repeats']);return
    entries=read_records(plan/'all_plan.csv')
    status=[]
    for entry in entries:
        config=json.loads(Path(entry['config']).read_text());run=Path(config['output'])
        status.append({**entry,'actual_status':'complete' if (run/'completion.json').is_file()
            else 'partial_not_resumed' if run.exists() else 'not_started'})
    write_records(work/'run_status.csv',status)
    print(json.dumps({'total':len(status),'complete':sum(r['actual_status']=='complete' for r in status)},indent=2))


if __name__=='__main__':main()
