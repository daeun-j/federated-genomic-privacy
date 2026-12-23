"""Final-study asset planning: all panel donors and audited four-tissue Census."""
from __future__ import annotations

import heapq
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import bootstrap
from .data import MISSING
from .final_protocol import order_key
from .io import read_records, sha256, write_json, write_records

MISSING_PERSON = MISSING | {'<na>', '<missing>', 'pooled', 'pool', 'mixed', 'unassigned',
                            'not available', 'unknown donor', 'pooled donors', 'multiple donors'}
TRUE_VALUES = {'true', '1', 'yes'}


def _required_text(value, field):
    value = str(value).strip()
    if value.lower() in MISSING_PERSON:
        raise ValueError(f'Verified crosswalk rows need nonmissing {field}')
    return value


def _person_id(value, field='donor identity'):
    value = _required_text(value, field)
    if any(delimiter in value for delimiter in (',', ';', '|')):
        raise ValueError(f'{field} is a pooled/ambiguous donor label; a single person is required')
    return value


def _usable_person_id(value):
    try:
        _person_id(value)
    except ValueError:
        return False
    return True


def asset_config(repository, profile):
    base = json.loads((Path(repository) / 'configs/pilot_assets.json').read_text())
    base.update(profile=profile['profile'], seed=profile['seed'])
    spec = profile['gsfm']
    per_block = spec['candidate_loci'] // len(spec['block_starts'])
    if per_block * len(spec['block_starts']) != spec['candidate_loci']:
        raise ValueError('Candidate loci must divide evenly across blocks')
    base['gsfm'].update(donors_per_site=None, window_size=spec['window_size'], stride=spec['window_size'],
        regions=[{'chromosome': '1', 'start': start + j * spec['candidate_spacing'],
                  'end': start + j * spec['candidate_spacing'] + spec['window_size']}
                 for start in spec['block_starts'] for j in range(per_block)])
    return base


def gsfm_paths(root, request):
    root = Path(root)
    regional = json.loads((root / 'assets/gsfm/regional_manifest.json').read_text())
    return {'vcf': str(root / 'assets/gsfm/regional.vcf.gz'),
            'reference_fasta': str(root / 'assets/gsfm/reference.fa'), 'panel': str(root / 'assets/gsfm/samples.panel'),
            'vcf_assembly': regional['assembly'], 'reference_assembly': regional['assembly'],
            'regions': request['gsfm']['regions'], 'window_size': request['gsfm']['window_size'],
            'stride': request['gsfm']['stride'], 'strict_snp_windows': False,
            'donors_by_site': regional['donors_by_site']}


def reuse_models(root, source):
    root, source = Path(root), Path(source)
    for name in ('hyenadna-small', 'scgpt'):
        directory = source / 'assets/models' / name
        marker = directory / 'download_provenance.json'
        if not marker.is_file():
            raise ValueError(f'No completed, tracked model download: {marker}')
        saved = json.loads(marker.read_text())
        files = saved['files']
        pairs = files.items() if isinstance(files, dict) else [(r['name'], r['sha256']) for r in files]
        for filename, digest in pairs:
            if sha256(directory / filename) != digest:
                raise ValueError('Previously downloaded model failed its provenance hash')
        target = root / 'assets/models' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.resolve() != directory.resolve():
                raise FileExistsError('Another model directory already occupies the final asset path')
        else:
            target.symlink_to(directory.resolve(), target_is_directory=True)


def _filter(tissue):
    return f'tissue_general == {json.dumps(tissue)} and disease == "normal" and is_primary_data == True'


def _tables(census, tissue, *, cells=False):
    columns = ['dataset_id', 'donor_id'] + (['soma_joinid'] if cells else [])
    return iter(census['census_data']['homo_sapiens'].obs.read(value_filter=_filter(tissue), column_names=columns))


def inventory(root, profile):
    import cellxgene_census as api
    output = Path(root) / 'assets/gefm'
    marker = output / 'inventory_complete.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if sha256(output / 'source_donor_inventory.csv') != saved['inventory_sha256']:
            raise ValueError('Frozen Census inventory changed')
        if saved.get('blocking_issues'):
            raise ValueError('; '.join(saved['blocking_issues']))
        return saved
    release_file = output / 'census_release.json'
    if release_file.exists():
        release = json.loads(release_file.read_text())
    else:
        release = api.get_census_version_description(profile['gefm']['census_version'])
        write_json(release_file, release)
    rows = []
    excluded_cells = Counter()
    with api.open_soma(census_version=release['release_build']) as census:
        datasets = census['census_info']['datasets'].read().concat().to_pandas()
        collections = dict(zip(datasets['dataset_id'].astype(str), datasets['collection_id'].astype(str)))
        for site, tissue in profile['gefm']['sites'].items():
            counts = Counter()
            print(f'[final metadata only] {site}: {tissue}', flush=True)
            for table in _tables(census, tissue):
                data = table.to_pandas()
                data['donor_id'] = data['donor_id'].astype(str).str.strip()
                valid_donor = data['donor_id'].map(_usable_person_id).astype(bool)
                excluded_cells[site] += int((~valid_donor).sum())
                data = data[valid_donor]
                for (dataset, donor), n in data.groupby(['dataset_id', 'donor_id'], observed=True).size().items():
                    counts[str(dataset), str(donor)] += int(n)
            rows.extend({'site': site, 'tissue': tissue, 'dataset_id': dataset,
                         'collection_id': collections.get(dataset, ''), 'source_donor_id': donor, 'cells': count}
                        for (dataset, donor), count in sorted(counts.items()))
    path = output / 'source_donor_inventory.csv'
    write_records(path, rows)
    template = output / 'donor_crosswalk_TEMPLATE.csv'
    keys = sorted({(r['dataset_id'], r['source_donor_id']) for r in rows})
    write_records(template, [{'dataset_id': d, 'source_donor_id': s, 'donor_id': '', 'verified': False,
                             'identity_evidence': '', 'independence_evidence': ''} for d, s in keys])
    report = {'census_version': release['release_build'], 'inventory_sha256': sha256(path),
              'source_donor_keys_not_independent_people': len(keys), 'expression_downloaded': False,
              'excluded_cells_with_unknown_or_pooled_donor_by_site': dict(excluded_cells),
              'status': 'identity_crosswalk_required_before_counting_independent_donors',
              'tissues_fixed': list(profile['gefm']['sites'].values())}
    report['blocking_issues'] = ([f'Only {len(keys)} known source-donor keys in the fixed four tissues; cannot reach the {sum(profile["role_counts"].values())}-person cohort even before identity deduplication']
                                 if len(keys) < sum(profile['role_counts'].values()) else [])
    write_json(marker, report)
    if report['blocking_issues']:
        raise ValueError('; '.join(report['blocking_issues']))
    return report


def identity_map(rows):
    result = {}
    for r in rows:
        if str(r.get('verified', '')).strip().lower() not in TRUE_VALUES:
            continue
        # Older six-column reviewed crosswalks remain supported. If a richer audit
        # explicitly marks identity/independence/training eligibility unverified,
        # changing only its aggregate verified flag must not promote those rows.
        for field in ('identity_verified', 'independence_verified', 'training_eligible'):
            if field in r and str(r[field]).strip().lower() not in TRUE_VALUES:
                raise ValueError(f'Verified crosswalk contradicts {field}; finish the source review first')
        dataset = _required_text(r.get('dataset_id', ''), 'dataset_id')
        source = _person_id(r.get('source_donor_id', ''), 'source_donor_id')
        canonical = _person_id(r.get('donor_id', ''), 'canonical donor identity')
        _required_text(r.get('identity_evidence', ''), 'identity evidence')
        _required_text(r.get('independence_evidence', ''), 'independence evidence')
        key = dataset, source
        if key in result and result[key] != canonical:
            raise ValueError('Conflicting canonical identity for one source donor')
        result[key] = canonical
    return result


def choose_people(source_rows, mapping, spec, *, seed=42):
    counts = Counter()
    for r in source_rows:
        canonical = mapping.get((r['dataset_id'], r['source_donor_id']))
        if canonical:
            counts[canonical, r['site'], r['dataset_id']] += int(r['cells'])
    by_person = defaultdict(list)
    for (donor, site, dataset), n in counts.items():
        if n >= spec['minimum_cells_per_donor']:
            by_person[donor].append((n, site, dataset))
    chosen = {}
    for donor in sorted(by_person, key=lambda d: order_key(d, seed))[:spec['maximum_candidate_donors']]:
        n, site, dataset = min(by_person[donor], key=lambda v: (-v[0], v[1], v[2]))
        chosen[donor] = {'donor_id': donor, 'site': site, 'dataset_id': dataset, 'available_cells': n}
    return chosen


def census_plan(root, profile, crosswalk):
    import cellxgene_census as api
    output = Path(root) / 'assets/gefm'
    inventory(root, profile)
    if not crosswalk or not Path(crosswalk).is_file():
        raise ValueError(f'Review {output / "donor_crosswalk_TEMPLATE.csv"}; supply --crosswalk. Dataset/collection prefixes alone do not prove distinct people.')
    digest = sha256(crosswalk)
    marker = output / 'selection_plan.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous['crosswalk_sha256'] != digest:
            raise ValueError('Crosswalk changed after selection; use a new final root')
        return previous
    source_rows = read_records(output / 'source_donor_inventory.csv')
    mapping = identity_map(read_records(crosswalk))
    chosen = choose_people(source_rows, mapping, profile['gefm'], seed=profile['seed'])
    counts = Counter(r['site'] for r in chosen.values())
    issues = []
    if len(chosen) < sum(profile['role_counts'].values()):
        issues.append(f'Only {len(chosen)} reviewed canonical donors; need {sum(profile["role_counts"].values())} before post-dedup/query checks')
    for site in profile['gefm']['sites']:
        if counts[site] < profile['minimum_donors_per_site']:
            issues.append(f'{site}: only {counts[site]} reviewed donors')
    write_json(output / 'donor_feasibility.json', {'reviewed_people': len(chosen), 'people_by_site': dict(counts),
        'blocking_issues': issues, 'normal_primary_cells_only': True, 'no_tissue_fallback': True,
        'identity': 'user_reviewed_evidence_not_automatically_genetically_validated'})
    if issues:
        raise ValueError('; '.join(issues) + '; no expression downloaded or donor threshold lowered')
    release = json.loads((output / 'census_release.json').read_text())['release_build']
    reservoirs = defaultdict(list)
    cap = profile['gefm']['cells_per_donor']
    with api.open_soma(census_version=release) as census:
        for site, tissue in profile['gefm']['sites'].items():
            for table in _tables(census, tissue, cells=True):
                for row in table.to_pandas().itertuples(index=False):
                    donor = mapping.get((str(row.dataset_id), str(row.donor_id).strip()))
                    person = chosen.get(donor)
                    if not person or person['site'] != site or person['dataset_id'] != str(row.dataset_id):
                        continue
                    cell = int(row.soma_joinid)
                    entry = (-int(order_key(cell, profile['seed']), 16), cell)
                    heap = reservoirs[donor]
                    if len(heap) < cap:
                        heapq.heappush(heap, entry)
                    elif entry > heap[0]:
                        heapq.heapreplace(heap, entry)
    if any(len(reservoirs[d]) != cap for d in chosen):
        raise ValueError('Frozen metadata could not supply the exact per-donor cell budget')
    for donor, person in chosen.items():
        person['soma_joinids'] = sorted(cell for _, cell in reservoirs[donor])
    # Archive the reviewed source, not a generated claim of identity verification.
    write_records(output / 'reviewed_crosswalk.csv', read_records(crosswalk))
    result = {'census_version': release, 'crosswalk_sha256': digest,
              'archived_crosswalk_sha256': sha256(output / 'reviewed_crosswalk.csv'),
              'people': list(chosen.values()), 'canonical_sources': [
                  {'dataset_id': d, 'source_donor_id': s, 'donor_id': donor}
                  for (d, s), donor in sorted(mapping.items()) if donor in chosen],
              'identity_scope': 'user_reviewed_cross_dataset_identity_and_independence_evidence',
              'tissues': profile['gefm']['sites']}
    write_json(marker, result)
    return result


def download_gefm(root, profile):
    import cellxgene_census as api
    output = Path(root) / 'assets/gefm'
    plan = json.loads((output / 'selection_plan.json').read_text())
    mapping = {(r['dataset_id'], r['source_donor_id']): r['donor_id'] for r in plan['canonical_sources']}
    with api.open_soma(census_version=plan['census_version']) as census:
        for site in profile['gefm']['sites']:
            target = output / (site + '.h5ad')
            marker = Path(str(target) + '.source.json')
            if target.exists():
                previous = json.loads(marker.read_text()) if marker.exists() else {}
                if previous.get('sha256') != sha256(target) or previous.get('selection_sha256') != sha256(output / 'selection_plan.json'):
                    raise ValueError('Existing final AnnData differs from its frozen provenance')
                continue
            people = [r for r in plan['people'] if r['site'] == site]
            ids = sorted(cell for p in people for cell in p['soma_joinids'])
            print(f'[final raw counts] {site}: {len(people)} donors / {len(ids)} cells', flush=True)
            data = api.get_anndata(census, organism='Homo sapiens', X_name='raw', obs_coords=np.asarray(ids, dtype=np.int64),
                obs_column_names=['soma_joinid', 'dataset_id', 'donor_id', 'cell_type', 'tissue_general', 'assay', 'disease'],
                var_column_names=['feature_id', 'feature_name'])
            if set(map(int, data.obs['soma_joinid'])) != set(ids) or data.n_obs != len(ids):
                raise ValueError('Expression cells differ from the frozen metadata selection')
            data.obs['source_donor_id'] = data.obs['donor_id'].astype(str)
            inventory_rows = read_records(output / 'source_donor_inventory.csv')
            study = {r['dataset_id']: r['collection_id'] for r in inventory_rows}
            data.obs['source_study'] = [study[str(d)] for d in data.obs['dataset_id']]
            data.obs['donor_id'] = [mapping[str(d), str(s).strip()] for d, s in
                                    zip(data.obs['dataset_id'], data.obs['source_donor_id'])]
            observed = Counter(data.obs['donor_id'])
            if set(observed) != {p['donor_id'] for p in people} or set(observed.values()) != {profile['gefm']['cells_per_donor']}:
                raise ValueError('Downloaded canonical donor/cell budgets differ')
            if set(data.obs['tissue_general'].astype(str)) != {profile['gefm']['sites'][site]}:
                raise ValueError('Downloaded tissue differs from the required site')
            data.uns['donor_identity_scope'] = plan['identity_scope']
            data.uns['reviewed_crosswalk_sha256'] = plan['crosswalk_sha256']
            partial = output / (site + '.part.h5ad')
            data.write_h5ad(partial, compression='gzip')
            os.replace(partial, target)
            write_json(marker, {'sha256': sha256(target), 'selection_sha256': sha256(output / 'selection_plan.json'),
                               'census_version': plan['census_version'], 'donors': len(people), 'cells': len(ids)})
