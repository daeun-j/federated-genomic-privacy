#!/usr/bin/env python3
"""Explicit fresh-server data/model steps for HyenaDNA-small and Geneformer V1 6L."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
from fedgfm_privacy.core.io import read_records,write_records,write_json,sha256

BENCHMARK_REVISION='605d8539830e16c85abe7826990958303ffc5e1c'
GSFM_COUNTS=dict(train=100,holdout=120,validation=8,shadow_train=100,shadow_holdout=100)
GEFM_COUNTS=dict(train=160,holdout=320,validation=176,shadow_train=160,shadow_holdout=160)


def script(name,*args):
    command=[sys.executable,str(REPO/'scripts'/name),*map(str,args)]
    print('[server preparation]', ' '.join(command),flush=True)
    subprocess.run(command,cwd=REPO,check=True)


def helper(name):
    spec=importlib.util.spec_from_file_location(name,REPO/'scripts'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def verified_marker(directory,name,field='output_sha256'):
    directory=Path(directory);marker=directory/name
    if not marker.is_file():return False
    entries=json.loads(marker.read_text()).get(field)
    if not isinstance(entries,dict) or not entries:raise ValueError('Source completion marker lacks verified artifact hashes')
    for filename,digest in entries.items():
        if sha256(directory/filename)!=digest:raise ValueError('Completed source changed: '+str(directory/filename))
    return True


def initialize(args):
    paths=json.loads((REPO/'configs/paths_template.json').read_text())
    data,models,assets,work=[getattr(args,k).resolve() for k in ('data_root','model_root','assets_root','work_root')]
    for root in (data,models,assets,work):
        if root==REPO or REPO in root.parents:raise ValueError('Keep large data/models/runs outside github_v2')
    paths.update(data_root=str(data),native_assets_root=str(assets),work_root=str(work),device=args.device,
        source_path_prefix=args.source_path_prefix or str(data),
        utility_manifests={'GSFM':str(data/'utility_v1/gsfm_grouped/utility.jsonl.gz'),
                           'GEFM':str(data/'utility_v1/gefm/utility.jsonl.gz')})
    for override in paths['models'].values():
        for key,value in list(override.items()):
            if key=='checkpoint_path':override[key]=str(models/Path(value).relative_to('workspace/models'))
            elif key in {'vocab_path','gene_median_path','model_args_path'}:
                override[key]=str(assets/Path(value).relative_to('workspace/assets'))
    if args.paths.exists() and json.loads(args.paths.read_text())!=paths:
        raise ValueError('Server paths already fixed; choose a new paths file and work root')
    write_json(args.paths,paths)
    print('[server paths]',args.paths.resolve(),flush=True)


def gsfm_assets(output):
    """Fetch reference, panel and index only, never the full chromosome VCF."""
    import pysam
    from fedgfm_privacy.core.bootstrap import fetch
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    spec=json.loads((REPO/'configs/pilot_assets.json').read_text())['gsfm']
    base=spec['vcf_url'].rsplit('/',1)[0]
    urls={'source_vcf':spec['vcf_url'],'source_chr1.vcf.gz.tbi':spec['vcf_url']+'.tbi',
        'samples.panel':spec['panel_url'],'reference.fa.gz':spec['reference_url'],
        'source_manifest.txt':base+'/20190312_biallelic_SNV_and_INDEL_MANIFEST.txt',
        'source_readme.txt':base+'/20190312_biallelic_SNV_and_INDEL_README.txt'}
    request={'strategy':'reference_panel_index_only_then_bounded_32kb_loci',
        'urls':urls,'full_upstream_VCF_downloaded':False}
    marker=output/'inspection_request.json'
    if marker.is_file() and json.loads(marker.read_text())!=request:raise ValueError('GSFM source request changed')
    write_json(marker,request)
    files=[]
    for name,url in urls.items():
        if name=='source_vcf':continue
        path=fetch(url,output/name);files.append({'file':name,'url':url,'sha256':sha256(path)})
    index_md5=helper('download_local_gsfm_regions').publisher_index_checksum(
        output/'source_manifest.txt',spec['vcf_url'].rsplit('/',1)[1],output/'source_chr1.vcf.gz.tbi')
    reference=output/'reference.fa';extraction=output/'reference_extraction.json'
    compressed=sha256(output/'reference.fa.gz')
    if extraction.is_file():
        saved=json.loads(extraction.read_text())
        if saved['compressed_sha256']!=compressed or saved['fasta_sha256']!=sha256(reference):
            raise ValueError('Extracted reference changed')
    else:
        if reference.exists():raise FileExistsError('Untracked existing reference')
        partial=output/'reference.part.fa'
        with gzip.open(output/'reference.fa.gz','rb') as source,partial.open('xb') as destination:
            shutil.copyfileobj(source,destination,8*1024*1024)
        os.replace(partial,reference)
        write_json(extraction,{'compressed_sha256':compressed,'fasta_sha256':sha256(reference)})
    pysam.faidx(str(reference))
    write_json(output/'download_complete.json',{'files':files,'fasta_sha256':sha256(reference),
        'fasta_index_sha256':sha256(str(reference)+'.fai'),'publisher_source_index_md5_verified':True,
        'source_index_publisher_md5':index_md5,'publisher_full_VCF_md5_verified':False,
        'full_upstream_VCF_downloaded':False})


def check_counts(directory,expected):
    rows=read_records(Path(directory)/'candidates.jsonl.gz')
    people={r['donor_id']:r['split'] for r in rows};counts=dict(Counter(people.values()))
    if counts!=expected:raise ValueError('Donor counts differ from the declared revised setup: '+str(counts))
    from fedgfm_privacy.core.native_preflight import validate_rows
    validate_rows(rows)
    marker=json.loads((Path(directory)/'run_binding.json').read_text())
    if marker['manifest_sha256']!=sha256(Path(directory)/'candidates.jsonl.gz'):
        raise ValueError('Frozen run manifest changed')
    return counts


def bind_gsfm(directory):
    directory=Path(directory)
    if (directory/'run_binding.json').exists():return check_counts(directory,GSFM_COUNTS)
    rows=read_records(directory/'units.jsonl.gz')
    if {(str(r['chromosome']),int(r['start']),int(r['end'])) for r in rows}!= {
            ('1',16500000,16532000),('1',98250000,98282000)}:
        raise ValueError('Fresh GSFM selection differs from the declared two active loci; stop for source review')
    if dict(Counter({r['donor_id']:r['split'] for r in rows}.values()))!=GSFM_COUNTS:
        raise ValueError('Fresh GSFM recruitment did not yield the declared428-donor allocation')
    for row in rows:row['member']=int(row['split'] in {'train','shadow_train'})
    from fedgfm_privacy.core.native_preflight import validate_rows
    validate_rows(rows)
    write_records(directory/'candidates.jsonl.gz',rows);write_records(directory/'queries.jsonl.gz',rows)
    write_records(directory/'public_roster.jsonl',list({r['donor_id']:{'donor_id':r['donor_id'],'site':r['site']} for r in rows}.values()))
    write_json(directory/'run_binding.json',{'family':'GSFM','manifest_sha256':sha256(directory/'candidates.jsonl.gz'),
        'queries_sha256':sha256(directory/'queries.jsonl.gz'),'role_counts':GSFM_COUNTS,
        'protocol_sha256':sha256(directory/'protocol.json'),'native_model_preflight_pending':True,
        'regenerated_source_only_assignment_not_byte_identical_replay_certification':True})
    return check_counts(directory,GSFM_COUNTS)


def prepare_gsfm(paths):
    data=Path(paths['data_root']);source=data/'gsfm/source_assets';audit=data/'gsfm/longer_input_audit'
    gsfm_assets(source)
    if not verified_marker(audit,'feasibility.json','artifact_sha256'):
        script('audit_sequences.py','--source-root',source,'--output',audit,'--fetch-larger-panel-metadata')
    target=data/paths['arms']['GSFM']
    if not verified_marker(target,'dataset_complete.json'):
        script('freeze_sequences.py','--profile',REPO/'configs/balanced_shadow.json',
            '--audit-root',audit,'--output',target)
    bind_gsfm(target)


def prepare_gefm(paths):
    data=Path(paths['data_root']);metadata=data/'gefm/OneK1K_author_pools'
    if not verified_marker(metadata,'source_metadata_complete.json'):
        script('recover_pools.py','--output',metadata)
    raw=data/'revised_5pct_primary/gefm_onek1k_raw_download'
    if not verified_marker(raw,'RAW_COMPLETE.json'):
        script('prepare_expression.py','--metadata',metadata,'--output',raw,'--download')
    if json.loads((raw/'RAW_COMPLETE.json').read_text())['candidate_subjects']!=976:
        raise ValueError('OneK1K source did not yield the declared976donors; do not silently change recruitment')
    target=data/paths['arms']['GEFM']
    if not (target/'run_binding.json').is_file():
        script('freeze_expression.py','--source',raw,'--output',target.parent)
    check_counts(target,GEFM_COUNTS)


def prepare_utility(paths):
    data=Path(paths['data_root']);gs=Path(paths['utility_manifests']['GSFM']);ge=Path(paths['utility_manifests']['GEFM'])
    check_counts(data/paths['arms']['GSFM'],GSFM_COUNTS);check_counts(data/paths['arms']['GEFM'],GEFM_COUNTS)
    if not (gs.parent/'READY.json').exists():
        script('prepare_gsfm_utility.py','--output',gs.parent,'--privacy-manifest',data/paths['arms']['GSFM']/'candidates.jsonl.gz',
            '--source-revision',BENCHMARK_REVISION)
    if not (ge.parent/'selection.json').exists():
        script('prepare_onek1k_utility.py','prepare','--metadata',data/'gefm/OneK1K_author_pools',
            '--assignments',data/paths['arms']['GEFM']/'donor_assignments.csv','--output',ge.parent)
    if not (ge.parent/'READY.json').exists():script('prepare_onek1k_utility.py','download','--output',ge.parent)
    check_utility(paths)


def check_utility(paths):
    from fedgfm_privacy.core.utility_contract import validate_manifest
    reports={}
    for family,filename in paths['utility_manifests'].items():
        manifest=Path(filename);rows=read_records(manifest)
        marker=json.loads((manifest.parent/'READY.json').read_text())
        if marker.get('status')!='actual_labelled_raw_utility_ready' or marker.get('manifest_sha256')!=sha256(manifest):
            raise ValueError('Utility completion marker does not match the labelled manifest')
        membership=read_records(Path(paths['data_root'])/paths['arms'][family]/'candidates.jsonl.gz')
        report=validate_manifest(rows,membership)
        if family=='GSFM':
            counts=Counter((r['task'],r['label'],r['evaluation_split']) for r in rows)
            selection=json.loads((manifest.parent/'selection.json').read_text())
            if selection.get('suites',['genomic_benchmarks'])==['genomic_benchmarks']:
                expected={(task,label,role):number for task in ('human_nontata_promoters','human_enhancers_cohn')
                    for label in ('negative','positive') for role,number in (('train',2000),('validation',500),('test',500))}
                if dict(counts)!=expected:raise ValueError('GSFM utility differs from the declared 12,000-sequence panel')
            else:
                expected={(t,l,s):n for t,l,s,n in selection['selected_counts']}
                if dict(counts)!=expected or {r['task'] for r in rows}!=set(selection['tasks']):
                    raise ValueError('GSFM utility differs from the frozen selection.json panel')
        elif report['group_counts']!={'train':88,'validation':44,'test':44}:
            raise ValueError('GEFM utility differs from the declared 88/44/44-donor panel')
        reports[family]=report
    return reports


def download_hyena(directory):
    from huggingface_hub import HfApi,snapshot_download
    directory=Path(directory);marker=directory/'download_provenance.json';request_file=directory/'download_request.json'
    if marker.exists():
        for row in json.loads(marker.read_text())['files']:
            if sha256(directory/row['name'])!=row['sha256']:raise ValueError('Previously downloaded HyenaDNA changed')
        return
    repository='LongSafari/hyenadna-small-32k-seqlen-hf'
    if request_file.exists():request=json.loads(request_file.read_text())
    else:
        if directory.exists() and any(directory.iterdir()):raise FileExistsError('Untracked model folder; use a fresh model root')
        replay=os.environ.get('LEAN48_RECEIPT')
        revision=json.loads(Path(replay).read_text())['models']['hyenadna-small']['hyena_revision'] if replay else HfApi().model_info(repository).sha
        if not revision:raise ValueError('HyenaDNA original revision is missing')
        request={'repository':repository,'resolved_revision':revision}
        write_json(request_file,request)
    if request['repository']!=repository:raise ValueError('Wrong HyenaDNA repository')
    snapshot_download(repository,revision=request['resolved_revision'],local_dir=str(directory))
    files=[p for p in directory.rglob('*') if p.is_file() and '.cache' not in p.parts and p!=marker]
    if not (directory/'config.json').is_file() or not any(p.suffix in {'.safetensors','.bin'} for p in files):
        raise ValueError('HyenaDNA model or original config is missing')
    write_json(marker,{**request,'files':[{'name':str(p.relative_to(directory)),'sha256':sha256(p)} for p in sorted(files)],
        'native_forward_backward_verified':False,'custom_code_requires_review_before_trust_remote_code':True})


def models(paths):
    hyena=paths['models']['gsfm_hyenadna_small']['checkpoint_path']
    gene=Path(paths['models']['gefm_geneformer_v1']['checkpoint_path'])
    download_hyena(hyena)
    script('download_geneformer_v1.py','--output',gene.parent,'--models','geneformer-v1-10m')
    script('prepare_donor_native_inputs.py','assets','--assets',paths['native_assets_root'],'--models','geneformer-v1-10m')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['init','gsfm','gefm','utility','models','check'])
    parser.add_argument('--paths',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,default=Path('workspace'))
    parser.add_argument('--model-root',type=Path,default=Path('workspace'))
    parser.add_argument('--assets-root',type=Path,default=Path('workspace'))
    parser.add_argument('--work-root',type=Path,default=Path('workspace'))
    parser.add_argument('--source-path-prefix',help='For copied local freezes only; fresh downloads default to data_root')
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if args.stage=='init':initialize(args);return
    paths=json.loads(args.paths.read_text())
    if args.stage=='gsfm':prepare_gsfm(paths)
    elif args.stage=='gefm':prepare_gefm(paths)
    elif args.stage=='utility':prepare_utility(paths)
    elif args.stage=='models':models(paths)
    else:
        result={family:check_counts(Path(paths['data_root'])/paths['arms'][family],counts)
                for family,counts in [('GSFM',GSFM_COUNTS),('GEFM',GEFM_COUNTS)]}
        write_json(Path(paths['work_root'])/'data_counts_check.json',result)
        write_json(Path(paths['work_root'])/'utility_counts_check.json',check_utility(paths))
    print('[completed preparation step]',args.stage,'(training is separate)',flush=True)


if __name__=='__main__':main()
