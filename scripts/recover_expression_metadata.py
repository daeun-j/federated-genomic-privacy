#!/usr/bin/env python3
"""Recover original CELLxGENE observation metadata without reading expression X.

Network execution belongs to the parent agent.  The original, pinned source
H5AD is opened through range reads; only /obs elements are decoded.  Census
observation_joinid is joined explicitly to the original observation_joinid.
No original-H5AD row ordering or donor-to-sample/date guess is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import aiohttp

import h5py
import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[1]
ROOT = REPOSITORY.parent
SOURCE = ROOT / 'local_public_data_2026-10-26/donor_redesign/gefm_primary'
DESTINATION = ROOT / 'local_public_data_2026-10-26/donor_redesign/v3/metadata'
RELEASE = '2025-11-08'
BASE = 'https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/cell-census/' + RELEASE + '/h5ads/'
PATTERN = re.compile(r'joinid|donor|sample|batch|library|lane|run|process|date|replicat|tissue|anatom|region|fraction|dissoc|fresh|frozen|platform|assay|cell.?type|disease|condition|sex|age|parity|brca|surgery|risk|bmi|smok|ethnic|ancestr|cause|death|quality|qc|mito|count|gene|read|umi', re.I)
NETWORK_TIMEOUT = 120
READ_RETRIES = 3


def digest(path):
    out = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            out.update(block)
    return out.hexdigest()


def json_out(path, value):
    path = Path(path)
    partial = path.with_name(path.name + '.part')
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    partial.replace(path)


def decode(value):
    if isinstance(value, bytes):
        return value.decode('utf-8')
    if isinstance(value, np.generic):
        return decode(value.item())
    if isinstance(value, np.ndarray):
        return [decode(v) for v in value]
    if isinstance(value, (tuple, list)):
        return [decode(v) for v in value]
    return value


def read_obs_column(group, name):
    """Decode a single anndata element, preserving categorical values."""
    from anndata.io import read_elem
    value = read_elem(group[name])
    if isinstance(value, pd.Categorical):
        return pd.Series(value)
    if isinstance(value, pd.Series):
        return value.reset_index(drop=True)
    value = np.asarray(value)
    if value.ndim != 1:
        raise ValueError('Observation field must be one-dimensional: ' + name)
    if value.dtype.kind in {'O', 'S'}:
        value = np.asarray([decode(v) for v in value], dtype=object)
    return pd.Series(value)


def open_remote(url, block_size):
    import fsspec
    timeout = aiohttp.ClientTimeout(total=NETWORK_TIMEOUT, connect=min(30, NETWORK_TIMEOUT),
                                    sock_read=min(90, NETWORK_TIMEOUT))
    fs = fsspec.filesystem('http', client_kwargs={'trust_env': True, 'timeout': timeout})
    info = fs.info(url)
    remote = fs.open(url, 'rb', block_size=block_size,
                     cache_type='blockcache', cache_options={'maxblocks': 64})
    return fs, info, remote


def inventory(site, spec, destination, block_size):
    url = BASE + spec['dataset_id'] + '.h5ad'
    print('[source obs inventory]', site, url, flush=True)
    fs, info, remote = open_remote(url, block_size)
    with remote, h5py.File(remote, 'r') as handle:
        obs = handle['obs']
        columns = decode(obs.attrs.get('column-order', list(obs.keys())))
        record = {'site': site, 'dataset_id': spec['dataset_id'], 'census_version': RELEASE,
            'source_uri': url, 'source_size_bytes': info.get('size'),
            'source_etag': info.get('ETag', info.get('etag')),
            'obs_index_field': decode(obs.attrs.get('_index', '_index')),
            'obs_columns': columns, 'available_join_key': 'observation_joinid' in obs,
            'matched_recovery_columns': [c for c in columns if PATTERN.search(c)],
            'element_metadata': {c: {'encoding': decode(obs[c].attrs.get('encoding-type', '')),
                                    'shape': list(obs[c].shape) if isinstance(obs[c], h5py.Dataset) else None,
                                    'keys': list(obs[c].keys()) if isinstance(obs[c], h5py.Group) else None}
                                 for c in columns},
            'count_matrix_decoded': False, 'whole_source_checksum_verified': False}
    destination.mkdir(parents=True, exist_ok=True)
    json_out(destination / (site + '.source_obs_inventory.json'), record)
    print('[obs inventory complete]', site, len(columns), 'columns', flush=True)
    return record


def candidate_cells(source, site, spec, scope):
    """Get label-free candidate rows from the already frozen raw-source plan."""
    plan = json.loads((source / 'selection_plan.json').read_text())
    chosen = plan['sites'][site]
    if chosen['dataset_id'] != spec['dataset_id']:
        raise ValueError('Pinned dataset and source plan differ')
    data = pd.read_parquet(source / (site + '.metadata.parquet'))
    condition = chosen['selected_stratum']
    donors = {p['canonical_subject_code'] for p in chosen['people']}
    data = data.loc[
        data['canonical_subject_code'].astype(str).isin(donors)
        & (data['assay_ontology_term_id'].astype(str) == condition['assay_ontology_term_id'])
        & (data['cell_type_ontology_term_id'].astype(str) == condition['cell_type_ontology_term_id'])].copy()
    if scope == 'reserve':
        import anndata
        stored = anndata.read_h5ad(source / ('raw_reserve_' + site + '.h5ad'), backed='r')
        try:
            ids = set(stored.obs['soma_joinid'].astype(int))
        finally:
            stored.file.close()
        data = data.loc[data['soma_joinid'].isin(ids)].copy()
    if not data['soma_joinid'].is_unique or set(data['dataset_id'].astype(str)) != {spec['dataset_id']}:
        raise ValueError('Candidate soma IDs must be unique and from the pinned dataset')
    data['soma_joinid'] = data['soma_joinid'].astype('int64')
    return data.sort_values('soma_joinid').reset_index(drop=True)


def fetch_census_joinids(source, destination, sites, scope):
    import cellxgene_census
    request = json.loads((source / 'metadata_request.json').read_text())
    result = {}
    with cellxgene_census.open_soma(census_version=RELEASE) as census:
        schema = census['census_data']['homo_sapiens'].obs.schema
        json_out(destination / 'census_obs_schema.json', {'columns': schema.names,
                                                        'census_version': RELEASE})
        if 'observation_joinid' not in schema.names:
            raise ValueError('Census lacks original observation_joinid; no row-order fallback is allowed')
        for site in sites:
            target = candidate_cells(source, site, request['sites'][site], scope)
            target_ids = target['soma_joinid'].to_numpy(dtype=np.int64)
            frames = []
            for start in range(0, len(target_ids), 25000):
                frames.append(cellxgene_census.get_obs(census, 'homo_sapiens',
                    coords=target_ids[start:start + 25000],
                    column_names=['soma_joinid', 'dataset_id', 'donor_id', 'observation_joinid']))
                print('[census source identities]', site, min(start + 25000, len(target_ids)), '/', len(target_ids), flush=True)
            remote = pd.concat(frames, ignore_index=True)
            if not remote['soma_joinid'].is_unique or set(remote['soma_joinid']) != set(target_ids):
                raise ValueError('Census query did not return precisely the requested candidate cells')
            joined = target.merge(remote.rename(columns={'donor_id': 'census_source_donor_id',
                                                          'dataset_id': 'census_dataset_id'}),
                                  on='soma_joinid', how='left', validate='one_to_one')
            if not (joined['dataset_id'].astype(str) == joined['census_dataset_id'].astype(str)).all():
                raise ValueError('Census candidate/source dataset identity disagrees')
            if not (joined['source_donor_id'].astype(str) == joined['census_source_donor_id'].astype(str)).all():
                raise ValueError('Census candidate/source donor identity disagrees')
            if joined['observation_joinid'].isna().any() or not joined['observation_joinid'].is_unique:
                raise ValueError('Source observation identities missing or nonunique within dataset')
            output = destination / (site + '.census_cell_map.parquet')
            joined.to_parquet(output, index=False)
            result[site] = {'cells': len(joined), 'donors': joined['canonical_subject_code'].nunique(),
                            'sha256': digest(output)}
    json_out(destination / 'census_cell_map_complete.json', {
        'census_version': RELEASE, 'candidate_scope': scope,
        'selection_plan_sha256': digest(source / 'selection_plan.json'),
        'metadata_request_sha256': digest(source / 'metadata_request.json'), 'sites': result,
        'expression_matrix_read': False, 'membership_roles_used': False})


def _same_object(expected, actual):
    for key in ('size', 'ETag', 'etag'):
        if key in expected and key in actual and expected[key] != actual[key]:
            raise ValueError('Pinned original source object changed during metadata recovery')


def _read_remote_obs(url, block_size, name=None, expected_info=None):
    """Reopen on bounded network failures; never continue with a partial field."""
    last_error = None
    for attempt in range(1, READ_RETRIES + 1):
        try:
            fs, info, remote = open_remote(url, block_size)
            if expected_info is not None:
                _same_object(expected_info, info)
            with remote, h5py.File(remote, 'r') as handle:
                obs = handle['obs']
                if name is None:
                    available = list(decode(obs.attrs.get('column-order', list(obs.keys()))))
                    index = str(decode(obs.attrs.get('_index', '_index')))
                    if 'observation_joinid' not in obs:
                        raise ValueError('Original H5AD lacks observation_joinid; no identity guess is allowed')
                    values = read_obs_column(obs, 'observation_joinid')
                    result = {'available': available, 'index': index, 'source_keys': values}
                else:
                    if name not in obs:
                        raise ValueError('Original source observation field disappeared: ' + name)
                    result = read_obs_column(obs, name)
            _same_object(info, fs.info(url))
            return result, info
        except (OSError, TimeoutError, aiohttp.ClientError) as error:
            last_error = error
            print('[bounded source retry]', name or 'observation_joinid', attempt, '/', READ_RETRIES,
                  type(error).__name__, str(error)[:160], flush=True)
    raise RuntimeError('Original observation field failed after bounded retries: ' + str(name)) from last_error


def recover(site, spec, destination, block_size, columns, skip_complete=False):
    mapping_path = destination / (site + '.census_cell_map.parquet')
    mapping = pd.read_parquet(mapping_path)
    target_keys = mapping['observation_joinid'].astype(str)
    url = BASE + spec['dataset_id'] + '.h5ad'
    completed = destination / (site + '.recovered_obs.source.json')
    if skip_complete and completed.exists():
        saved = json.loads(completed.read_text())
        data_path = destination / (site + '.recovered_obs.parquet')
        if (saved['census_cell_map_sha256'] != digest(mapping_path)
                or saved['recovered_obs_sha256'] != digest(data_path)):
            raise ValueError('Previously completed source observation recovery changed')
        requested = saved['recovered_fields']
        if columns == ['__all_obs__'] and not saved.get('all_obs_columns_recovered', False):
            raise ValueError('Existing recovery did not include all observation fields')
        if columns not in (None, ['__all_obs__']) and not set(columns) <= set(requested):
            raise ValueError('Existing recovery lacks requested fields')
        print('[skip completed source obs]', site, saved['mapped_cells'], flush=True)
        return saved
    fingerprint = hashlib.sha256(json.dumps({'source_uri': url, 'map_sha256': digest(mapping_path)},
                                               sort_keys=True).encode()).hexdigest()
    cache = destination / 'column_cache' / site / fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    row_marker, row_path = cache / 'row_map.json', cache / 'row_positions.parquet'
    if row_marker.exists():
        stored = json.loads(row_marker.read_text())
        if digest(row_path) != stored['row_positions_sha256']:
            raise ValueError('Cached original observation row map changed')
        positions = pd.read_parquet(row_path)['source_position'].to_numpy(dtype=np.int64)
        available, index, info = stored['available'], stored['index'], stored['source_info']
        source_rows = int(stored['source_observation_rows'])
        fs, actual_info, remote = open_remote(url, block_size)
        remote.close()
        _same_object(info, actual_info)
        print('[cached source cell join]', site, len(positions), flush=True)
    else:
        print('[original source cell join begin]', site, flush=True)
        decoded, info = _read_remote_obs(url, block_size)
        source_keys = decoded['source_keys'].astype(str)
        if not source_keys.is_unique:
            raise ValueError('Original H5AD observation_joinid is not unique')
        positions = pd.Index(source_keys).get_indexer(target_keys)
        if (positions < 0).any():
            raise ValueError('Census candidates do not map completely to original H5AD source cells')
        available, index, source_rows = decoded['available'], decoded['index'], len(source_keys)
        pd.DataFrame({'source_position': positions}).to_parquet(row_path, index=False)
        json_out(row_marker, {'available': available, 'index': index, 'source_info': info,
            'source_observation_rows': source_rows, 'row_positions_sha256': digest(row_path),
            'census_cell_map_sha256': digest(mapping_path), 'join_key': 'observation_joinid',
            'row_order_assumed': False})
    if len(positions) != len(mapping):
        raise ValueError('Cached original row positions no longer match candidate observations')
    if columns == ['__all_obs__']:
        requested = list(available)
        missing_columns = []
    elif columns:
        requested = [c for c in columns if c in available]
        missing_columns = [c for c in columns if c not in available]
    else:
        requested = [c for c in available if PATTERN.search(c)]
        missing_columns = []
    if index not in requested:
        requested.append(index)
    if 'donor_id' in available and 'donor_id' not in requested:
        requested.append('donor_id')
    output, fields_used = mapping.copy(), []
    for number, name in enumerate(requested, 1):
        key = hashlib.sha256(name.encode()).hexdigest()
        field_path, field_marker = cache / (key + '.parquet'), cache / (key + '.json')
        if field_marker.exists():
            record = json.loads(field_marker.read_text())
            if record['name'] != name or digest(field_path) != record['sha256']:
                raise ValueError('Cached original observation field changed: ' + name)
            values = pd.read_parquet(field_path)['value']
            if len(values) != len(mapping):
                raise ValueError('Cached original observation field has a different cell count')
            fields_used.append('cache')
        else:
            print('[original obs field begin]', site, number, '/', len(requested), name, flush=True)
            source_values, _ = _read_remote_obs(url, block_size, name, expected_info=info)
            if len(source_values) != source_rows:
                raise ValueError('Original observation column length differs: ' + name)
            values = source_values.iloc[positions].reset_index(drop=True)
            partial = field_path.with_name(field_path.name + '.part')
            pd.DataFrame({'value': values}).to_parquet(partial, index=False)
            partial.replace(field_path)
            json_out(field_marker, {'name': name, 'sha256': digest(field_path),
                'source_info': info, 'census_cell_map_sha256': digest(mapping_path)})
            fields_used.append('remote')
        output['source__' + name] = values.reset_index(drop=True)
        print('[original obs field complete]', site, number, '/', len(requested), name, fields_used[-1], flush=True)
    if 'source__donor_id' in output:
        if not (output['source__donor_id'].astype(str) == output['census_source_donor_id'].astype(str)).all():
            raise ValueError('Original H5AD and Census donor identities differ for mapped cells')
    path = destination / (site + '.recovered_obs.parquet')
    partial = path.with_name(path.name + '.part')
    output.to_parquet(partial, index=False)
    partial.replace(path)
    record = {'site': site, 'dataset_id': spec['dataset_id'], 'census_version': RELEASE,
        'source_uri': url, 'source_size_bytes': info.get('size'),
        'source_etag': info.get('ETag', info.get('etag')),
        'source_observation_rows': source_rows, 'mapped_cells': len(output),
        'mapped_donors': output['canonical_subject_code'].nunique(),
        'original_row_order_assumed': False, 'join_key': 'observation_joinid',
        'source_donor_identity_matched': 'source__donor_id' in output,
        'requested_fields_missing': missing_columns, 'recovered_fields': requested,
        'all_obs_columns_recovered': set(available) <= set(requested),
        'column_cache_directory': str(cache.resolve()),
        'fields_reused_from_cache': fields_used.count('cache'),
        'network_timeout_seconds': NETWORK_TIMEOUT, 'network_read_retries': READ_RETRIES,
        'census_cell_map_sha256': digest(mapping_path), 'recovered_obs_sha256': digest(path),
        'count_matrix_decoded': False, 'whole_source_checksum_verified': False,
        'physical_batch_status': 'requires_author_metadata_semantics_and_donor_batch_graph_audit',
        'membership_roles_used': False, 'script_sha256': digest(__file__)}
    json_out(destination / (site + '.recovered_obs.source.json'), record)
    print('[source obs recovery complete]', site, len(output), 'cells', flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['inventory', 'census-joinids', 'recover'])
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=DESTINATION)
    parser.add_argument('--sites', nargs='+', default=['site_2', 'site_0', 'site_1', 'site_3'])
    parser.add_argument('--scope', choices=['eligible', 'reserve'], default='eligible')
    parser.add_argument('--columns', nargs='*')
    parser.add_argument('--all-obs', action='store_true',
                        help='Decode every /obs column, never X/raw; recommended for provenance recovery')
    parser.add_argument('--block-size', type=int, default=1024 * 1024)
    parser.add_argument('--timeout-seconds', type=int, default=120)
    parser.add_argument('--read-retries', type=int, default=3)
    parser.add_argument('--skip-complete', action='store_true')
    args = parser.parse_args()
    global NETWORK_TIMEOUT, READ_RETRIES
    NETWORK_TIMEOUT, READ_RETRIES = args.timeout_seconds, args.read_retries
    if NETWORK_TIMEOUT < 10 or not 1 <= READ_RETRIES <= 5:
        raise ValueError('Use bounded positive read timeouts and 1–5 attempts')
    if args.source.resolve() == args.output.resolve() or args.source.resolve() in args.output.resolve().parents:
        raise ValueError('Metadata recovery must be outside the immutable source root')
    args.output.mkdir(parents=True, exist_ok=True)
    specs = json.loads((args.source / 'metadata_request.json').read_text())['sites']
    if args.mode == 'census-joinids':
        fetch_census_joinids(args.source, args.output, args.sites, args.scope)
    else:
        function = inventory if args.mode == 'inventory' else recover
        records = {}
        for site in args.sites:
            values = [site, specs[site], args.output, args.block_size]
            if args.mode == 'recover':
                values.append(['__all_obs__'] if args.all_obs else args.columns)
                values.append(args.skip_complete)
            records[site] = function(*values)
        print(json.dumps({s: {k: v for k, v in r.items() if k in ['site', 'source_size_bytes', 'obs_columns', 'mapped_cells', 'mapped_donors']} for s, r in records.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
