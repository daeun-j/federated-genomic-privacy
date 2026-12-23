"""Relocate only utility file paths; preserve frozen identities, roles and content."""
import json
from pathlib import Path
from .io import read_records,write_records,write_json,sha256


def relocate(path,paths):
    prefix=paths.get('source_path_prefix','')
    return str(Path(paths['data_root'])/str(path)[len(prefix)+1:]) if prefix and str(path).startswith(prefix+'/') else str(path)


def bind_utility(paths,work,family):
    source=Path(paths['utility_manifests'][family]);ready=source.parent/'READY.json'
    if not ready.is_file():return str(source)
    original=json.loads(ready.read_text())
    if original.get('status')!='actual_labelled_raw_utility_ready' or original['manifest_sha256']!=sha256(source):
        raise ValueError('Original utility freeze is incomplete or changed')
    raw={relocate(path,paths):digest for path,digest in original.get('raw_sources_sha256',{}).items()}
    if any(sha256(path)!=digest for path,digest in raw.items()):raise ValueError('Relocated utility raw bytes differ')
    rows=read_records(source)
    for row in rows:
        if row.get('h5ad_path'):row['h5ad_path']=relocate(row['h5ad_path'],paths)
    output=Path(work)/'data/utility'/family.lower();manifest=output/'utility.jsonl.gz'
    request={'original_manifest_sha256':sha256(source),'original_ready_sha256':sha256(ready),
        'source_path_prefix':paths.get('source_path_prefix'),'data_root':paths['data_root']}
    marker=output/'relocation.json'
    if marker.exists():
        previous=json.loads(marker.read_text())
        if any(previous.get(k)!=v for k,v in request.items()) or sha256(manifest)!=previous['derived_manifest_sha256']:
            raise ValueError('Utility relocation changed; use a fresh work root')
    else:
        write_records(manifest,rows)
        write_json(marker,{**request,'derived_manifest_sha256':sha256(manifest)})
        write_json(output/'READY.json',{**original,'manifest_sha256':sha256(manifest),
            'raw_sources_sha256':raw,'source_ready_sha256':sha256(ready),
            'relocation_only_no_role_or_label_changes':True})
    return str(manifest)
