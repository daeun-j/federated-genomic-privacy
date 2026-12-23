"""Independent white-box observer of explicitly released global model pairs.

Publisher functions read private checkpoints. Scoring reads only the public
bundle and the observer's label-free candidate package. Evaluation labels
are joined afterwards in a separate, trusted step.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .io import read_records, write_records, write_json, sha256
from .training import load_parameters, load_buffers, parameters, gradients, alignment, evaluation_rng
from .adapters import build_adapter, set_mode

RECIPE_FIELDS = {
    'adapter','backbone','checkpoint_path','vocab_path','gene_median_path','model_args_path',
    'max_tokens','lora','trainable_regex','finetuning_mode','trust_remote_code','local_files_only',
    'mask_ratio','mask_value','pad_value','gene_column','n_bins','include_special_tokens',
    'query_seed','cell_microbatch_size','native_assets_root',
}
QUERY_FIELDS = {
    'candidate_id','donor_id','site','family','h5ad_path','cell_indices','cell_ids','donor_column',
    'n_cells','data_condition','sequence','chromosome','start','end','haplotype',
    'features','label',  # synthetic plumbing fixtures only; label is a task class, never membership
}
PRIVATE_FIELDS = {'member','expected_member','observed_member','split','cohort','client_uploads',
                  'previous_parameters','config','optimizer','privacy_rng','training_exposures'}
PUBLIC_STATE_FIELDS = {'round','trainable_parameters','public_buffers'}


def prepare_queries(private_manifest, output, *, candidate_ids=None):
    """Trusted simulation setup: copy candidate content, never membership roles."""
    rows = [{k:v for k,v in r.items() if k in QUERY_FIELDS} for r in read_records(private_manifest)
            if candidate_ids is None or r['candidate_id'] in candidate_ids]
    if candidate_ids is not None and {r['candidate_id'] for r in rows}!=set(candidate_ids):
        raise ValueError('Owned query package does not cover the evaluated candidate set')
    validate_queries(rows)
    if Path(output).exists():raise FileExistsError('Use a fresh observer query file')
    write_records(output,rows)
    return rows


def validate_queries(rows):
    if not rows or any(not {'candidate_id','donor_id'}.issubset(r) for r in rows):
        raise ValueError('Owned query must identify candidate and pseudonymous donor')
    if len({r['candidate_id'] for r in rows})!=len(rows):
        raise ValueError('Nonempty unique owned candidates are required')
    for row in rows:
        if set(row)-QUERY_FIELDS or PRIVATE_FIELDS.intersection(row):
            raise ValueError('Observer candidates must not contain membership/role/private fields')
        if not {'candidate_id','donor_id'}.issubset(row):
            raise ValueError('Owned query must identify candidate and pseudonymous donor')


def publish(run, output):
    run,output = Path(run),Path(output)
    if output.exists():raise FileExistsError('Public releases are immutable; use a fresh directory')
    config=json.loads((run/'run_config.json').read_text())
    if not (run/'completion.json').is_file():raise ValueError('Publish only completed runs')
    release={};pairs=[]
    def save(number, values, buffers):
        filename=f'global_{number:04d}.pt';path=output/filename
        if number in release:
            previous=torch.load(path,map_location='cpu',weights_only=True)
            if set(previous['trainable_parameters'])!=set(values) or any(
                not torch.equal(previous['trainable_parameters'][k],v) for k,v in values.items()):
                raise ValueError('Conflicting public weights for the same round')
            return
        output.mkdir(parents=True,exist_ok=True)
        torch.save({'round':number,'trainable_parameters':values,'public_buffers':buffers},path)
        release[number]={'path':filename,'sha256':sha256(path)}
    for checkpoint in sorted(run.glob('checkpoint_*.pt')):
        value=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if 'public_buffers' not in value:
            raise ValueError('Legacy checkpoint lacks explicit pretrained buffers; rerun the new protocol')
        number=int(value['round']);save(number,value['trainable_parameters'],value['public_buffers'])
        if number:
            save(number-1,value['previous_parameters'],value['public_buffers'])
            pairs.append({'before':number-1,'after':number})
    if 0 not in release or not pairs:raise ValueError('Original model and evaluated global pairs required')
    recipe={k:v for k,v in config.items() if k in RECIPE_FIELDS}
    index={'version':1,'threat_model':'external_whitebox_released_global_pairs',
        'recipe':recipe,'releases':release,'pairs':pairs,'channels':['GD','RA'],
        'public_defense_mechanism':{'name':config['defense'],
            'parameters':config.get('defense_kwargs',{}),
            'dp':({k:v for k,v in config.get('dp',{}).items()
                  if k in {'epsilon','delta','clip_norm','public_normalizer','adjacency'}}
                  if config['defense'] in {'donor_cdp','donor_ldp'} else {}),
            'independent_private_noise_seed_released':False},
        'declared_release_rounds':sorted(release),'client_uploads_released':False,
        'private_training_config_released':False}
    write_json(output/'public_index.json',index)
    return index


def score(bundle, query_manifest, output, *, device='cpu', native_summary=None):
    bundle=Path(bundle).resolve();index=json.loads((bundle/'public_index.json').read_text())
    if set(index['recipe'])-RECIPE_FIELDS or index.get('channels')!=['GD','RA']:
        raise ValueError('Unexpected observer recipe or channels')
    rows=read_records(query_manifest);validate_queries(rows)
    config={**index['recipe'],'device':device,'manifest':str(query_manifest)}
    if config['adapter']=='gefm':
        if native_summary is None:raise ValueError('Freeze observer-owned native inputs separately, without membership labels')
        config.update(frozen_native_summary=str(native_summary),native_source_manifest=str(query_manifest))
    adapter=build_adapter(config,rows);model=adapter.model
    expected=set(parameters(model));output_rows=[]
    def state(number):
        record=index['releases'][str(number)];path=(bundle/record['path']).resolve()
        if path.parent!=bundle or sha256(path)!=record['sha256']:
            raise ValueError('Public release changed or escaped its bundle')
        value=torch.load(path,map_location='cpu',weights_only=True)
        if set(value)!=PUBLIC_STATE_FIELDS or int(value['round'])!=number:
            raise ValueError('Public release contains private state or wrong round')
        if set(value['trainable_parameters'])!=expected:
            raise ValueError('Public trainable parameter schema differs from original model')
        return value
    original=state(0)
    def activate(value):
        load_parameters(model,value['trainable_parameters']);load_buffers(model,value['public_buffers'])
        set_mode(model,False,device)
    for number in [0,*[int(pair['after']) for pair in index['pairs']]]:
        value=original if not number else state(number);activate(value)
        for row in rows:
            with torch.no_grad(),evaluation_rng(config.get('query_seed',1729),row,device):
                loss=float(adapter.loss(model,row))
            output_rows.append({'candidate_id':row['candidate_id'],'donor_id':row['donor_id'],
                'round':number,'attack':'RA','score':-loss,'observation':'external_public_global'})
        if not number:continue
        pair=next(p for p in index['pairs'] if int(p['after'])==number)
        before=state(int(pair['before']));activate(before)
        delta={k:value['trainable_parameters'][k]-before['trainable_parameters'][k] for k in expected}
        for row in rows:
            result=alignment(gradients(adapter,row,config),delta)
            if result is not None:
                output_rows.append({'candidate_id':row['candidate_id'],'donor_id':row['donor_id'],
                    'round':number,'attack':'GD','score':result,'observation':'external_public_global_difference'})
    output=Path(output)
    if output.exists():raise FileExistsError('Use a new observer output directory')
    write_records(output/'scores.csv',output_rows)
    write_json(output/'protocol.json',{'public_index_sha256':sha256(bundle/'public_index.json'),
        'query_manifest_sha256':sha256(query_manifest),'native_summary_sha256':sha256(native_summary) if native_summary else None,
        'membership_labels_read':False,'client_uploads_read':False,'channels':['GD','RA'],
        'scores_sha256':sha256(output/'scores.csv')})
    return output_rows


def join_evaluation(observer_output, private_scores, *, public_bundle):
    """Trusted evaluator only: attach ground truth after independent scoring."""
    observer_output=Path(observer_output)
    protocol=json.loads((observer_output/'protocol.json').read_text())
    if (protocol.get('membership_labels_read') is not False or protocol.get('client_uploads_read') is not False
            or protocol['scores_sha256']!=sha256(observer_output/'scores.csv')
            or protocol['public_index_sha256']!=sha256(Path(public_bundle)/'public_index.json')):
        raise ValueError('Invalid independently scored external output')
    public=read_records(observer_output/'scores.csv')
    expected={ (r['candidate_id'],int(r['round']),r['attack']):r for r in private_scores
        if r['attack'] in {'GD','RA'} and r.get('control','original')=='original'}
    found={}
    for row in public:
        key=(row['candidate_id'],int(row['round']),row['attack'])
        if key not in expected or key in found or PRIVATE_FIELDS.intersection(row):
            raise ValueError('External prediction key is missing, duplicated, or privileged')
        if row['donor_id']!=expected[key]['donor_id']:
            raise ValueError('Observer donor/query mapping changed')
        found[key]={**expected[key],'score':float(row['score']),
                    'external_independent_recomputation':True}
    if set(found)!=set(expected):raise ValueError('External query/round coverage differs from evaluated run')
    return list(found.values())
