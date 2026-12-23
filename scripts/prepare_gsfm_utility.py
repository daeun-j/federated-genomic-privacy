#!/usr/bin/env python3
"""Pinned public GSFM utility benchmarks: Genomic Benchmarks, Nucleotide Transformer and ClinVar."""
from __future__ import annotations
import argparse
from collections import defaultdict,Counter
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import re
import zipfile

import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
from fedgfm_privacy.core.io import write_records,write_json,read_records,sha256
from fedgfm_privacy.downstream.gsfm import (NT_DATASET,NT_REVISION,NT_TASKS,CLINVAR_DATASET,CLINVAR_REVISION,
    CLINVAR_FILE,CLINVAR_TASK,CLINVAR_WINDOW,HG38_URL,GENOMIC_BENCHMARK_TASKS,SUITES)

TASKS=GENOMIC_BENCHMARK_TASKS
GB='genomic_benchmarks'


def fetch(url,path,maximum):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    marker=path.with_name(path.name+'.origin.json')
    if path.exists():
        value=json.loads(marker.read_text())
        if value['url']!=url or value['sha256']!=sha256(path):raise ValueError('Downloaded source changed')
        return path
    request=urllib.request.Request(url,headers={'User-Agent':'fedgfm-privacy/0.5'})
    part=path.with_name(path.name+'.part')
    with urllib.request.urlopen(request,timeout=90) as response,part.open('xb') as stream:
        size=0
        for block in iter(lambda:response.read(1024*1024),b''):
            size+=len(block)
            if size>maximum:raise ValueError('Public source exceeds declared bounded download')
            stream.write(block)
    part.replace(path);write_json(marker,{'url':url,'sha256':sha256(path),'bytes':size})
    return path


def canonical(sequence):
    reverse=sequence.translate(str.maketrans('ACGTN','TGCAN'))[::-1]
    return hashlib.sha256(min(sequence,reverse).encode()).hexdigest()


def freeze_records(records,privacy_chromosomes,*,seed=1729,train_cap=2000,eval_cap=500,
                   split_policy='new_component_disjoint'):
    """Connect coordinate overlaps and exact/reverse-complement duplicates.

    Genomic Benchmarks rows are connected globally (original behaviour); NT and ClinVar
    rows are connected within their own task, because each task has its own probe.
    """
    retained=[];excluded=Counter()
    for row in records:
        chromosome=str(row['chromosome']).removeprefix('chr')
        if chromosome in privacy_chromosomes:excluded['privacy_chromosome']+=1;continue
        if not row['sequence'] or set(row['sequence'])-set('ACGTN'):
            excluded['invalid_sequence']+=1;continue
        retained.append(dict(row,chromosome=chromosome))
    def scope(row):return '' if row.get('suite',GB)==GB else row['task']
    parent=list(range(len(retained)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[find(b)]=find(a)
    by_chr=defaultdict(list);seen={}
    for i,row in enumerate(retained):
        by_chr[scope(row),row['chromosome']].append(i);key=(scope(row),canonical(row['sequence']))
        if key in seen:union(i,seen[key])
        else:seen[key]=i
    for indices in by_chr.values():
        anchor=None;end=-1
        for i in sorted(indices,key=lambda j:(retained[j]['start'],retained[j]['end'])):
            row=retained[i]
            if anchor is not None and row['start']<end:union(i,anchor);end=max(end,row['end'])
            else:anchor=i;end=row['end']
    groups=defaultdict(list)
    for i,row in enumerate(retained):groups[find(i)].append(row)
    result=[]
    for rows in groups.values():
        if split_policy=='official_split_purge_both' and len({r['official_split'] for r in rows})>1:
            excluded['cross_official_split_component']+=len(rows);continue
        identity=hashlib.sha256(json.dumps(sorted((r['task'],r['source_id']) for r in rows)).encode()).hexdigest()
        number=int(hashlib.sha256(f'{seed}:{identity}'.encode()).hexdigest()[:8],16)/2**32
        split=('validation' if number<.2 else 'test' if number<.4 else 'train')
        if split_policy=='official_split_purge_both':
            split='test' if rows[0]['official_split']=='test' else ('validation' if number<.2 else 'train')
        for row in rows:
            result.append({**row,'evaluation_split':split,'group_id':'genomic_component:'+identity,
                'group_unit':'connected_genomic_overlap_or_exact_reverse_complement','family':'GSFM'})
    selected=[];bins=defaultdict(list)
    for row in result:bins[row['task'],row['label'],row['evaluation_split']].append(row)
    tasks=sorted({r['task'] for r in result})
    labels={task:sorted({r['label'] for r in result if r['task']==task}) for task in tasks}
    role_caps={(task,split):min(train_cap if split=='train' else eval_cap,
        *[len(bins[task,label,split]) for label in labels[task]])
        for task in tasks for split in ('train','validation','test')}
    for (task,label,split),rows in sorted(bins.items()):
        cap=role_caps[task,split]
        selected.extend(sorted(rows,key=lambda r:hashlib.sha256(f'{seed}:{r["candidate_id"]}'.encode()).hexdigest())[:cap])
    for task in tasks:
        for split in ('train','validation','test'):
            if {r['label'] for r in selected if r['task']==task and r['evaluation_split']==split}!=set(labels[task]):
                raise ValueError(f'Benchmark task {task} lacks a labelled class/role after source-only overlap filtering; remove it from the task list')
            if role_caps[task,split]<100:
                raise ValueError(f'Fewer than 100 sequences per class/role for {task} after overlap controls; remove it from the task list')
    sizes=defaultdict(int)
    for row in result:sizes[row['task'],row['group_id']]+=1
    largest={task:max(n for (t,_),n in sizes.items() if t==task) for task in tasks}
    return selected,{'excluded':dict(excluded),'selected_records':len(selected),'tasks':tasks,
        'largest_dependence_group_by_task':largest,
        'selected_counts':[[t,l,sp,sum((r['task'],r['label'],r['evaluation_split'])==(t,l,sp) for r in selected)]
                           for t in tasks for l in labels[t] for sp in ('train','validation','test')],
        'counts':{str(key):sum((r['task'],r['label'],r['evaluation_split'])==key for r in selected) for key in bins},
        'reference_assembly':'GRCh38','excluded_privacy_chromosomes':sorted(privacy_chromosomes),
        'exact_and_reverse_complement_components_cross_roles':False,'near_homology_excluded':False,
        'official_train_test_preserved_after_exclusions':split_policy=='official_split_purge_both',
        'split_policy':split_policy,'published_benchmark_score_comparability_claimed':False,'seed':seed,
        'train_cap_per_task_class':train_cap,'evaluation_cap_per_task_class':eval_cap}


def collect_genomic_benchmarks(sources,source_revision):
    import yaml
    requested=source_revision or 'main'
    commit=json.loads(fetch('https://api.github.com/repos/ML-Bioinfo-CEITEC/genomic_benchmarks/commits/'+requested,
        sources/'benchmark_commit.json',2*1024*1024).read_text())['sha']
    if source_revision and commit!=source_revision:raise ValueError('Benchmark source revision differs from the requested pin')
    zenodo=json.loads(fetch('https://zenodo.org/api/records/16605299',sources/'zenodo_16605299.json',4*1024*1024).read_text())
    files={r['key']:r for r in zenodo['files']};records=[]
    for task in TASKS:
        base=f'https://raw.githubusercontent.com/ML-Bioinfo-CEITEC/genomic_benchmarks/{commit}/datasets/{task}/'
        metadata=yaml.safe_load(fetch(base+'metadata.yaml',sources/task/'metadata.yaml',65536).read_text())
        if metadata['version']!=0 or any('GRCh38' not in r['url'] for r in metadata['classes'].values()):
            raise ValueError('Unexpected benchmark version/reference assembly')
        item=files[task+'_v0.zip'];archive=fetch(item['links']['self'],sources/(task+'.zip'),512*1024*1024)
        algorithm,expected=item['checksum'].split(':',1)
        if algorithm!='md5' or hashlib.md5(archive.read_bytes()).hexdigest()!=expected:
            raise ValueError('Official Zenodo checksum does not match sequence archive')
        with zipfile.ZipFile(archive) as cache:
            names={name.lstrip('/') : name for name in cache.namelist()}
            for split in ('train','test'):
                for label in ('negative','positive'):
                    coordinates=fetch(base+f'{split}/{label}.csv.gz',sources/task/split/(label+'.csv.gz'),32*1024*1024)
                    table=pd.read_csv(coordinates,dtype={'id':str,'region':str})
                    for row in table.to_dict('records'):
                        suffix=f'{task}/{split}/{label}/{row["id"]}.txt'
                        matches=[name for name in (suffix,'./'+suffix) if name in names]
                        if len(matches)!=1:raise ValueError('Official coordinate ID does not identify one cached sequence')
                        sequence=cache.read(names[matches[0]]).decode().strip().upper()
                        if len(sequence)!=int(row['end'])-int(row['start']):
                            raise ValueError('Cached sequence length differs from GRCh38 coordinate span')
                        records.append({'task':task,'label':label,'sequence':sequence,'chromosome':str(row['region']),
                            'start':int(row['start']),'end':int(row['end']),'official_split':split,
                            'source_id':f'{split}:{label}:{row["id"]}',
                            'candidate_id':f'utility:{task}:{split}:{label}:{row["id"]}','suite':GB})
    return records,{'benchmark_commit':commit,'zenodo_record':'16605299'}


def collect_nucleotide_transformer(sources,tasks):
    """Pinned revised NT downstream tasks; coordinates come from each record name (chrN:start-end|k)."""
    from huggingface_hub import hf_hub_download
    pattern=re.compile(r'^(chr[^:]+):(\d+)-(\d+)')
    records=[]
    for task in tasks:
        if task not in NT_TASKS:raise ValueError('Unknown Nucleotide Transformer task: '+task)
        for split in ('train','test'):
            path=hf_hub_download(NT_DATASET,f'{task}/{split}.parquet',repo_type='dataset',revision=NT_REVISION,
                                 local_dir=str(sources/'nucleotide_transformer'))
            table=pd.read_parquet(path)
            if not {'sequence','name','label'}<=set(table.columns):
                raise ValueError(f'Unexpected Nucleotide Transformer columns for {task}: {list(table.columns)}')
            for index,row in enumerate(table.to_dict('records')):
                match=pattern.match(str(row['name']))
                if not match:raise ValueError(f'Cannot read coordinates from NT record name {row["name"]!r}')
                sequence=str(row['sequence']).upper()
                start,end=int(match.group(2)),int(match.group(3))
                if len(sequence)!=end-start:raise ValueError('NT sequence length differs from its coordinate span')
                records.append({'task':task,'label':str(int(row['label'])),'sequence':sequence,'chromosome':match.group(1),
                    'start':start,'end':end,'official_split':split,'source_id':f'{split}:{task}:{index}',
                    'candidate_id':f'utility:nt:{task}:{split}:{index}','suite':'nucleotide_transformer'})
    return records,{'nucleotide_transformer_dataset':NT_DATASET,'nucleotide_transformer_revision':NT_REVISION,
                    'nucleotide_transformer_tasks':list(tasks)}


def collect_clinvar(sources):
    """ClinVar missense variants; ref/alt windows are cut from pinned UCSC hg38 (no remote dataset code is run)."""
    import gzip
    import shutil
    import pysam
    table=pd.read_csv(fetch(f'https://huggingface.co/datasets/{CLINVAR_DATASET}/resolve/{CLINVAR_REVISION}/{CLINVAR_FILE}',
        sources/'clinvar'/'vep_pathogenic_coding.csv',64*1024*1024),dtype={'CHROM':str})
    needed={'CHROM','POS','REF','ALT','INT_LABEL','split'}
    if not needed<=set(table.columns):raise ValueError('Unexpected ClinVar columns: '+str(list(table.columns)))
    archive=fetch(HG38_URL,sources/'hg38'/'hg38.fa.gz',1536*1024*1024)
    fasta=sources/'hg38'/'hg38.fa'
    if not fasta.exists():
        part=fasta.with_name('hg38.fa.part')
        with gzip.open(archive,'rb') as source,part.open('wb') as target:shutil.copyfileobj(source,target,1024*1024)
        part.replace(fasta)
    if not Path(str(fasta)+'.fai').exists():pysam.faidx(str(fasta))
    reference=pysam.FastaFile(str(fasta));half=CLINVAR_WINDOW//2;records=[];skipped=defaultdict(int)
    def clean(text):
        text=text.upper()
        return ''.join(c if c in 'ACGT' else 'N' for c in text)
    for row in table.to_dict('records'):
        chrom,position,ref,alt=str(row['CHROM']),int(row['POS']),str(row['REF']).upper(),str(row['ALT']).upper()
        if len(ref)!=1 or len(alt)!=1 or alt not in 'ACGT':skipped['not_a_single_nucleotide_variant']+=1;continue
        if chrom not in reference.references:skipped['contig_missing_from_reference']+=1;continue
        start=position-1-half;end=start+CLINVAR_WINDOW
        if start<0 or end>=reference.get_reference_length(chrom):skipped['window_outside_chromosome']+=1;continue
        window=clean(reference.fetch(chrom,start,end))
        if window[half]!=ref:skipped['reference_allele_mismatch']+=1;continue
        variant=window[:half]+alt+window[half+1:]
        identifier=f'{chrom}:{position}:{ref}>{alt}'
        records.append({'task':CLINVAR_TASK,'label':str(int(row['INT_LABEL'])),'sequence':variant,'ref_sequence':window,
            'chromosome':chrom,'start':start,'end':end,'official_split':str(row['split']),
            'source_id':f'{row["split"]}:{identifier}','candidate_id':f'utility:clinvar:{identifier}','suite':'clinvar'})
    return records,{'clinvar_dataset':CLINVAR_DATASET,'clinvar_revision':CLINVAR_REVISION,'clinvar_window':CLINVAR_WINDOW,
                    'clinvar_reference':HG38_URL,
                    'clinvar_reference_sha256':json.loads(archive.with_name(archive.name+'.origin.json').read_text())['sha256'],'clinvar_skipped_before_freeze':dict(skipped),
                    'clinvar_representation':'[ref_embedding, alt_embedding - ref_embedding]'}


def prepare(output,privacy_manifest,*,source_cache=None,source_revision=None,suites=(GB,),
            nt_tasks=NT_TASKS,train_cap=2000,eval_cap=500):
    output=Path(output)
    if (output/'READY.json').exists():raise FileExistsError('Utility freeze already exists')
    suites=list(dict.fromkeys(suites))
    if not suites or set(suites)-set(SUITES):raise ValueError('suites must be a non-empty subset of '+', '.join(SUITES))
    sources=Path(source_cache) if source_cache else output/'sources';sources.mkdir(parents=True,exist_ok=True)
    records=[];provenance={}
    if GB in suites:
        rows,info=collect_genomic_benchmarks(sources,source_revision);records+=rows;provenance.update(info)
    if 'nucleotide_transformer' in suites:
        rows,info=collect_nucleotide_transformer(sources,list(nt_tasks));records+=rows;provenance.update(info)
    if 'clinvar' in suites:
        rows,info=collect_clinvar(sources);records+=rows;provenance.update(info)
    chromosomes={str(r['chromosome']).removeprefix('chr') for r in read_records(privacy_manifest)}
    selected,report=freeze_records(records,chromosomes,train_cap=train_cap,eval_cap=eval_cap)
    write_records(output/'utility.jsonl.gz',selected)
    write_json(output/'selection.json',{**report,**provenance,'suites':suites,
        'privacy_manifest_sha256':sha256(privacy_manifest),'target_privacy_scores_used':False})
    write_json(output/'READY.json',{'status':'actual_labelled_raw_utility_ready','family':'GSFM','suites':suites,
        'manifest_sha256':sha256(output/'utility.jsonl.gz'),'raw_sources_sha256':{
            str(p.resolve()):sha256(p) for p in sources.rglob('*')
            if p.is_file() and '.cache' not in p.parts and p.suffix!='.part'
            and p.name not in {'hg38.fa','hg38.fa.gz'} and not p.name.endswith('.fai')},
        'selection_sha256':sha256(output/'selection.json')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--privacy-manifest',required=True,type=Path)
    p.add_argument('--source-cache',type=Path)
    p.add_argument('--source-revision',help='Exact source commit for the Genomic Benchmarks coordinate/metadata release')
    p.add_argument('--suites',nargs='+',default=[GB],choices=SUITES)
    p.add_argument('--nt-tasks',nargs='+',default=list(NT_TASKS),choices=NT_TASKS)
    p.add_argument('--train-cap',type=int,default=2000,help='Records per task and class for fitting the probe')
    p.add_argument('--eval-cap',type=int,default=500,help='Records per task and class for validation and for test')
    args=p.parse_args()
    prepare(args.output,args.privacy_manifest,source_cache=args.source_cache,source_revision=args.source_revision,
            suites=args.suites,nt_tasks=args.nt_tasks,train_cap=args.train_cap,eval_cap=args.eval_cap)
