"""Pretraining-source overlap audit with explicit unknown/exclusion states."""
from __future__ import annotations

from collections import Counter


def export_active(repository,work,paths):
    """Bind documented corpus status to actual local preflight hashes, when available."""
    import json
    from pathlib import Path
    from .io import write_records,write_json
    repository,work=Path(repository),Path(work)
    documented=json.loads((repository/'configs/backbones/pretraining_provenance.json').read_text())
    lookup={r['backbone']:r for r in documented};result=[]
    for name,override in paths['models'].items():
        config=json.loads((repository/'configs/backbones'/(name+'.json')).read_text())
        model=config['backbone'];report=work/'preflight'/(model+'.json')
        preflight=json.loads(report.read_text()) if report.is_file() else {}
        result.append({**lookup[model],'family':'GSFM' if config['adapter']=='gsfm' else 'GEFM',
            'actual_checkpoint_path':override['checkpoint_path'],
            'actual_checkpoint_present':Path(override['checkpoint_path']).exists(),
            'preflight_status':preflight.get('status','not_run'),
            'actual_checkpoint_file_sha256':preflight.get('checkpoint_file_sha256',{}),
            'pretraining_absence_certified':False})
    write_records(work/'provenance/active_pretraining_overlap.csv',[
        {k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in result])
    write_json(work/'provenance/active_pretraining_overlap.json',result)
    return result


def pretraining_overlap(rows, checkpoints):
    output = []
    for checkpoint in checkpoints:
        known_sources = set(checkpoint.get('known_pretraining_dataset_ids', []))
        excluded = set(checkpoint.get('verified_excluded_candidate_ids', []))
        evidence = checkpoint.get('exclusion_evidence', '')
        if excluded and not evidence:
            raise ValueError('Verified exclusions require a documented evidence source')
        for row in rows:
            overlap = sorted(set(row.get('dataset_ids', [])) & known_sources)
            output.append({'backbone': checkpoint['backbone'], 'checkpoint_id': checkpoint['checkpoint_id'],
                           'candidate_id': row['candidate_id'], 'family': row['family'],
                           'known_dataset_source_overlap': ','.join(overlap),
                           'exact_candidate_exclusion_verified': row['candidate_id'] in excluded,
                           'evidence': evidence if row['candidate_id'] in excluded else '',
                           'pretraining_unit_membership': 'verified_excluded' if row['candidate_id'] in excluded else 'unknown',
                           'reference_genome_pretraining': checkpoint.get('reference_genome_pretraining', 'unknown')})
    return output
