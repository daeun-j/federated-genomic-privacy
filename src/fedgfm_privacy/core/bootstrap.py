"""Public pilot assets: pinned model, regional VCF, and metadata-first Census."""
from __future__ import annotations

import gzip
import json
import os
import shutil
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import sha256, write_json, write_records


def fetch(url, destination):
    """Resume only validated byte ranges, publish completed downloads atomically."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    provenance = Path(str(destination) + '.source.json')
    if destination.exists():
        if not provenance.exists():
            raise FileExistsError(f'Untracked existing file: {destination}; do not overwrite it')
        saved = json.loads(provenance.read_text())
        if saved['url'] != url or saved['sha256'] != sha256(destination):
            raise ValueError(f'Existing asset differs from its provenance: {destination}')
        return destination
    partial = Path(str(destination) + '.part')
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
        try:
            with urllib.request.urlopen(request, timeout=120) as source:
                status = getattr(source, 'status', 200)
                if status == 206 and not source.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise ValueError('Server returned an inconsistent byte range')
                append = status == 206 and offset > 0
                expected = source.headers.get('Content-Length')
                transferred = 0
                with partial.open('ab' if append else 'wb') as target:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        transferred += len(block)
                        target.write(block)
                if expected is not None and transferred != int(expected):
                    raise OSError('Incomplete download; retain .part for resumption')
                if partial.stat().st_size == 0:
                    raise ValueError('Downloaded file is empty')
            os.replace(partial, destination)
            write_json(provenance, {'url': url, 'bytes': destination.stat().st_size,
                                   'sha256': sha256(destination), 'publisher_checksum_verified': False})
            return destination
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError('Download did not complete')


def freeze(root, config):
    root = Path(root).resolve()
    repository = Path(__file__).resolve().parents[3]
    if root == repository or repository in root.parents:
        raise ValueError('Keep downloaded models and genomic data outside the code repository/release')
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'bootstrap_request.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Asset settings changed; use a new root rather than alter a frozen pilot')
    write_json(path, config)
    return root


def models(root, config, *, scgpt_local=None):
    from huggingface_hub import HfApi, snapshot_download
    from .scgpt_checkpoint import load_state, standard_attention_state, constructor_arguments
    root = Path(root)
    hyena = root / 'assets/models/hyenadna-small'
    marker = hyena / 'download_provenance.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        commit = previous['resolved_revision']
        for saved in previous['files']:
            if not (hyena / saved['name']).is_file() or sha256(hyena / saved['name']) != saved['sha256']:
                raise ValueError('Pinned HyenaDNA snapshot changed; use a fresh asset root')
    else:
        commit = HfApi().model_info(config['hyena_repository'], revision=config['hyena_revision']).sha
        snapshot_download(config['hyena_repository'], revision=commit, local_dir=str(hyena))
    files = [p for p in hyena.rglob('*') if p.is_file() and '.cache' not in p.parts
             and p.name != marker.name]
    if not (hyena / 'config.json').is_file() or not any(p.suffix in {'.bin', '.safetensors'} for p in files):
        raise ValueError('HyenaDNA snapshot lacks config or pretrained weights')
    write_json(marker, {'repository': config['hyena_repository'], 'resolved_revision': commit,
                        'files': [{'name': str(p.relative_to(hyena)), 'sha256': sha256(p)} for p in files],
                        'custom_code_requires_review_before_trust_remote_code': True})
    scgpt = root / 'assets/models/scgpt'
    scgpt.mkdir(parents=True, exist_ok=True)
    existing = scgpt / 'download_provenance.json'
    if existing.exists():
        previous = json.loads(existing.read_text())
        for name, digest in previous['files'].items():
            if sha256(scgpt / name) != digest:
                raise ValueError('scGPT files changed after their first validation')
    if not all((scgpt / name).exists() for name in ('best_model.pt', 'args.json', 'vocab.json')):
        if scgpt_local is None:
            import gdown
            raw = root / 'assets/models/scgpt_official_download'
            raw.mkdir(parents=True, exist_ok=True)
            gdown.download_folder(config['scgpt_folder_url'], output=str(raw), quiet=False, use_cookies=False)
        else:
            raw = Path(scgpt_local)
        for name in ('best_model.pt', 'args.json', 'vocab.json'):
            choices = list(raw.rglob(name))
            if len(choices) != 1:
                raise ValueError(f'Need exactly one official {name}. Drive quotas may require a manual download; use --scgpt-local')
            target = scgpt / name
            if target.exists() and sha256(target) != sha256(choices[0]):
                raise ValueError('Refusing to mix different scGPT checkpoint folders')
            if not target.exists():
                shutil.copyfile(choices[0], target)
    vocab = json.loads((scgpt / 'vocab.json').read_text())
    if not isinstance(vocab, dict) or any(token not in vocab for token in ('<pad>', '<cls>')):
        raise ValueError('Original vocabulary must include its original <pad>/<cls> token IDs; never append or resize')
    state = standard_attention_state(load_state(scgpt / 'best_model.pt'))
    args = constructor_arguments(json.loads((scgpt / 'args.json').read_text()), state)
    if int(state['encoder.embedding.weight'].shape[0]) != max(vocab.values()) + 1:
        raise ValueError('scGPT vocabulary and pretrained embedding table disagree')
    write_json(scgpt / 'model_constructor.json', args)
    write_json(scgpt / 'download_provenance.json', {'official_folder': config['scgpt_folder_url'],
        'delivery': 'user_provided_local_files' if scgpt_local else 'official_gdrive_download',
        'publisher_checksum_verified': False,
        'files': {name: sha256(scgpt / name) for name in ('best_model.pt', 'args.json', 'vocab.json')},
        'state_key_conversion': 'official_Wqkv_to_standard_in_proj_only',
        'native_strict_loading_still_required': True})


def gsfm(root, config):
    import pysam
    from ..data.gsfm import read_superpopulation_panel
    root, spec = Path(root), config['gsfm']
    directory = root / 'assets/gsfm'
    directory.mkdir(parents=True, exist_ok=True)
    panel = fetch(spec['panel_url'], directory / 'samples.panel')
    ref_gz = fetch(spec['reference_url'], directory / 'reference.fa.gz')
    reference = directory / 'reference.fa'
    if not reference.exists():
        partial = directory / 'reference.fa.part'
        with gzip.open(ref_gz, 'rb') as source, partial.open('wb') as target:
            shutil.copyfileobj(source, target)
        os.replace(partial, reference)
    pysam.faidx(str(reference))
    index = fetch(spec['vcf_url'] + '.tbi', directory / 'source.vcf.gz.tbi')
    local = directory / 'regional.vcf.gz'
    marker = directory / 'regional_manifest.json'
    if marker.exists():
        recorded = json.loads(marker.read_text())
        if recorded['sha256'] != sha256(local):
            raise ValueError('Regional VCF changed')
        return recorded
    if local.exists():
        raise FileExistsError('Untracked regional VCF; use a fresh root')
    populations = read_superpopulation_panel(panel)
    selected, missing = {}, {}
    rng = np.random.default_rng(config['seed'])
    # Range access reads the three declared regions, not the full chromosome VCF.
    try:
        source = pysam.VariantFile(spec['vcf_url'], index_filename=str(index))
    except OSError as exc:
        raise RuntimeError('Remote indexed VCF needs an HTTPS-enabled htslib and byte-range access. Check server/proxy access; no whole-genome fallback was started.') from exc
    with source:
        available = set(source.header.samples)
        for site, donors in populations.items():
            missing[site] = sorted(set(donors) - available)
            candidates = sorted(set(donors) & available)
            rng.shuffle(candidates)
            limit = spec.get('donors_per_site')
            selected[site] = sorted(candidates if limit is None else candidates[:int(limit)])
            if len(selected[site]) < 5:
                raise ValueError('Fewer than five actual donors in a population')
        source.subset_samples([d for values in selected.values() for d in values])
        partial = directory / 'regional.part.vcf.gz'
        regions = sorted(spec['regions'], key=lambda r: (str(r['chromosome']), int(r['start'])))
        last = {}
        count = 0
        with pysam.VariantFile(str(partial), 'wz', header=source.header) as target:
            for region in regions:
                chromosome, start, end = str(region['chromosome']), int(region['start']), int(region['end'])
                if start < last.get(chromosome, -1) or end <= start:
                    raise ValueError('Regions must be nonoverlapping zero-based half-open intervals')
                last[chromosome] = end
                for record in source.fetch(chromosome, start, end):
                    target.write(record)
                    count += 1
        if not count:
            raise ValueError('No variants retrieved; check assembly and region names')
    os.replace(partial, local)
    pysam.tabix_index(str(local), preset='vcf', force=True)
    recorded = {'assembly': spec['assembly'], 'regions': spec['regions'], 'donors_by_site': selected,
                'panel_donors_absent_from_release': missing, 'variant_records': count,
                'source': spec['vcf_url'], 'sha256': sha256(local),
                'sampling': 'seeded_before_membership_assignment', 'scope': config['profile']}
    write_json(marker, recorded)
    return recorded


def choose_study(metadata, dataset_collections, *, minimum, maximum, min_cells, seed, used_donors=()):
    """Metadata-only, membership-blind study choice; unknown people never qualify."""
    from .data import MISSING
    data = metadata.copy()
    if maximum < minimum or minimum < 5 or min_cells < 1:
        raise ValueError('Require maximum >= minimum >= 5 donors and a positive cell budget')
    data['donor_id'] = data['donor_id'].astype(str)
    data = data[~data['donor_id'].str.lower().str.strip().isin(MISSING)]
    eligible = []
    for dataset, group in data.groupby('dataset_id', observed=True):
        collection = dataset_collections.get(str(dataset))
        if not collection:
            continue
        counts = group.groupby('donor_id', observed=True).size()
        donors = [str(d) for d, n in counts.items() if n >= min_cells and f'{collection}:{d}' not in used_donors]
        if len(donors) >= minimum:
            eligible.append((len(donors), str(dataset), str(collection), sorted(donors)))
    if not eligible:
        raise ValueError(f'No study has {minimum} known, nonoverlapping donors with at least {min_cells} cells each')
    _, dataset, collection, donors = sorted(eligible, key=lambda x: (-x[0], x[1]))[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(donors)
    return dataset, collection, sorted(donors[:maximum])


def census_plan(root, config):
    import cellxgene_census as census_api
    root, spec = Path(root), config['gefm']
    output = root / 'assets/gefm'
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'selection_plan.json'
    if marker.exists():
        return json.loads(marker.read_text())
    description = census_api.get_census_version_description(spec['census_version'])
    version = description['release_build']
    chosen, used, audit = {}, set(), []
    candidates_audit = []
    with census_api.open_soma(census_version=version) as census:
        datasets = census['census_info']['datasets'].read().concat().to_pandas()
        if any(k not in datasets for k in ('dataset_id', 'collection_id')):
            raise ValueError('Census release lacks dataset/collection provenance')
        collections = dict(zip(datasets['dataset_id'].astype(str), datasets['collection_id'].astype(str)))
        for index, (site, tissue) in enumerate(spec['sites'].items()):
            condition = f'tissue_general == {json.dumps(tissue)}'
            if spec.get('normal_only', True):
                condition += ' and disease == "normal"'
            if spec.get('primary_data_only', True):
                condition += ' and is_primary_data == True'
            print(f'[metadata] {site}: {tissue}; no expression matrix requested', flush=True)
            metadata = census_api.get_obs(census, 'Homo sapiens', value_filter=condition,
                column_names=['soma_joinid', 'dataset_id', 'donor_id', 'cell_type', 'tissue_general'])
            from .data import MISSING
            for dataset_id, group in metadata.groupby('dataset_id', observed=True):
                counts = group.groupby('donor_id', observed=True).size()
                collection_id = str(collections.get(str(dataset_id), ''))
                eligible = [str(d) for d, n in counts.items() if str(d).strip().lower() not in MISSING
                            and n >= spec['min_cells_per_donor'] and f'{collection_id}:{d}' not in used]
                candidates_audit.append({'site': site, 'tissue': tissue, 'dataset_id': str(dataset_id),
                    'collection_id': collection_id, 'metadata_cells': len(group),
                    'known_donors_with_enough_cells_and_no_previous_site': len(eligible),
                    'passes_minimum_donors': bool(collection_id) and len(eligible) >= spec['min_donors_per_site']})
            write_records(output / 'candidate_study_statistics.csv', candidates_audit)
            try:
                dataset, collection, donors = choose_study(metadata, collections,
                    minimum=spec['min_donors_per_site'], maximum=spec['max_donors_per_site'],
                    min_cells=spec['min_cells_per_donor'], seed=config['seed'] + index, used_donors=used)
            except ValueError as exc:
                audit.append({'site': site, 'tissue': tissue, 'metadata_cells': len(metadata), 'status': str(exc)})
                write_records(output / 'selection_failures.csv', audit)
                raise
            subset = metadata[metadata['dataset_id'].astype(str).eq(dataset) & metadata['donor_id'].astype(str).isin(donors)]
            selected_ids = []
            rng = np.random.default_rng(config['seed'] + index)
            for donor in donors:
                ids = subset.loc[subset['donor_id'].astype(str).eq(donor), 'soma_joinid'].to_numpy(dtype=np.int64)
                selected_ids.extend(map(int, rng.choice(ids, min(len(ids), spec['max_cells_per_donor']), replace=False)))
                used.add(f'{collection}:{donor}')
            chosen[site] = {'tissue': tissue, 'dataset_id': dataset, 'collection_id': collection,
                            'donor_ids': donors, 'soma_joinids': sorted(selected_ids)}
            audit.append({'site': site, 'tissue': tissue, 'dataset_id': dataset, 'collection_id': collection,
                          'selected_donors': len(donors), 'selected_cells': len(selected_ids)})
    result = {'census_version': version, 'release_description': description, 'sites': chosen,
              'selection': spec['selection'], 'raw_expression_downloaded': False,
              'identity_scope': 'collection_scoped_author_donor_id_cross_collection_linkage_unverified',
              'original_manuscript_four_studies_not_assumed': True, 'scope': config['profile']}
    write_records(output / 'selected_cohort_statistics.csv', audit)
    write_json(marker, result)
    return result


def gefm(root, config):
    import cellxgene_census as census_api
    root = Path(root)
    plan = census_plan(root, config)
    output = root / 'assets/gefm'
    with census_api.open_soma(census_version=plan['census_version']) as census:
        for site, selected in plan['sites'].items():
            target = output / (site + '.h5ad')
            marker = Path(str(target) + '.source.json')
            if target.exists():
                saved = json.loads(marker.read_text()) if marker.exists() else {}
                if saved.get('sha256') != sha256(target) or saved.get('selection_plan_sha256') != sha256(output / 'selection_plan.json'):
                    raise ValueError('Unverified existing AnnData file; use a new root')
                continue
            print(f'[raw counts] {site}: {len(selected["soma_joinids"])} cells', flush=True)
            data = census_api.get_anndata(census, organism='Homo sapiens', X_name='raw',
                obs_coords=np.asarray(selected['soma_joinids'], dtype=np.int64),
                obs_column_names=['soma_joinid', 'dataset_id', 'donor_id', 'cell_type', 'tissue_general', 'assay', 'disease'],
                var_column_names=['feature_id', 'feature_name'])
            if data.n_obs != len(selected['soma_joinids']):
                raise ValueError('Downloaded cell set differs from frozen selection')
            if set(map(int, data.obs['soma_joinid'])) != set(selected['soma_joinids']):
                raise ValueError('Census returned different cell identities')
            if set(data.obs['dataset_id'].astype(str)) != {selected['dataset_id']}:
                raise ValueError('Census returned cells from another dataset')
            data.obs['source_donor_id'] = data.obs['donor_id'].astype(str)
            data.obs['donor_id'] = selected['collection_id'] + ':' + data.obs['source_donor_id']
            data.obs['collection_id'] = selected['collection_id']
            data.obs['fl_site'] = site
            data.uns['census_release'] = plan['census_version']
            data.uns['donor_identity_scope'] = plan['identity_scope']
            partial = output / (site + '.part.h5ad')
            data.write_h5ad(partial, compression='gzip')
            os.replace(partial, target)
            write_json(marker, {'census_version': plan['census_version'], 'dataset_id': selected['dataset_id'],
                'collection_id': selected['collection_id'], 'donors': len(selected['donor_ids']),
                'cells': int(data.n_obs), 'genes': int(data.n_vars), 'sha256': sha256(target),
                'raw_counts_preserved': True, 'selection_plan_sha256': sha256(output / 'selection_plan.json')})


def configure(root, config):
    root = Path(root).resolve()
    repository = Path(__file__).resolve().parents[3]
    paths = json.loads((repository / 'configs/server_paths.json').read_text())
    regional = json.loads((root / 'assets/gsfm/regional_manifest.json').read_text())
    plan = json.loads((root / 'assets/gefm/selection_plan.json').read_text())
    required = [root / 'assets/gefm' / (site + '.h5ad') for site in plan['sites']]
    required += [root / 'assets/models/hyenadna-small/config.json', root / 'assets/models/scgpt/model_constructor.json']
    if any(not p.is_file() for p in required):
        raise ValueError('Download/validate both models and both modality inputs before configuring')
    paths.update(work_root=str(root / 'experiments'), device='cuda:0')
    paths['gsfm'] = {'vcf': str(root / 'assets/gsfm/regional.vcf.gz'),
        'reference_fasta': str(root / 'assets/gsfm/reference.fa'), 'panel': str(root / 'assets/gsfm/samples.panel'),
        'vcf_assembly': regional['assembly'], 'reference_assembly': regional['assembly'],
        'regions': config['gsfm']['regions'], 'window_size': config['gsfm']['window_size'],
        'stride': config['gsfm']['stride'], 'strict_snp_windows': False,
        'donors_by_site': regional['donors_by_site']}
    paths['gefm'] = {'sites': {site: str(root / 'assets/gefm' / (site + '.h5ad')) for site in plan['sites']},
                     'donor_column': 'donor_id', 'donor_map': {}, 'probe_batch_size': 16,
                     'drop_incomplete_batches': True, 'max_cells_per_donor': config['gefm']['max_cells_per_donor']}
    paths['models'] = {
        'gsfm_hyenadna_small': {'checkpoint_path': str(root / 'assets/models/hyenadna-small'), 'trainable_regex': None},
        'gefm_scgpt': {'checkpoint_path': str(root / 'assets/models/scgpt/best_model.pt'),
                       'vocab_path': str(root / 'assets/models/scgpt/vocab.json'),
                       'model_args_path': str(root / 'assets/models/scgpt/model_constructor.json'),
                       'gene_column': 'feature_name'}}
    paths['public_normalizer'] = {'GSFM': 256, 'GEFM': 256}
    paths['protocol'].update(rounds=20, seeds=[42], include_dp=False, include_shadow=False,
                             include_ablation=False, size_fractions=[])
    paths['utility']['GEFM'] = {'label_column': 'cell_type'}
    destination = root / 'server_paths_pilot.json'
    if destination.exists() and json.loads(destination.read_text()) != paths:
        raise ValueError('Generated pilot paths already differ; use a new root')
    write_json(destination, paths)
    write_json(root / 'pilot_scope.json', {'profile': config['profile'],
        'not_sufficient_for_final_1pct_fpr_claims': True,
        'gsfm_representation': 'phased_SNP_only_indels_omitted_not_full_haplotypes',
        'gefm_identity_scope': plan['identity_scope'], 'server_paths': str(destination)})
    return destination
