#!/usr/bin/env python3
"""Download only the frozen official chr1 regions for data-only inspection.

The complete upstream VCF is never downloaded as a fallback. Its publisher MD5
is deliberately not claimed as verified for the derived regional VCF.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / 'src'))
from fedgfm_privacy.core.final_assets import asset_config


def digest(path, algorithm='sha256'):
    result = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    partial = path.with_name(path.name + '.part')
    with partial.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    os.replace(partial, path)


def verified_copy(source_root, output_root, source_name, target_name, url):
    source = source_root / source_name
    marker = Path(str(source) + '.source.json')
    if not source.is_file() or not marker.is_file():
        raise ValueError(f'Completed, tracked source asset is required: {source}')
    saved = json.loads(marker.read_text())
    actual = digest(source)
    if saved.get('url') != url or saved.get('sha256') != actual or saved.get('bytes') != source.stat().st_size:
        raise ValueError(f'Source asset failed URL, size or hash verification: {source}')
    target = output_root / target_name
    if target.exists():
        if digest(target) != actual:
            raise ValueError(f'Existing copied asset changed: {target}')
    else:
        partial = target.with_name(target.name + '.part')
        with source.open('rb') as inp, partial.open('xb') as out:
            shutil.copyfileobj(inp, out, 8 * 1024 * 1024)
        os.replace(partial, target)
    return {'file': target_name, 'url': url, 'bytes': target.stat().st_size,
            'sha256': actual, 'copied_from_verified_local_asset': str(source)}


def publisher_index_checksum(manifest, remote_basename, local_index):
    matches = []
    for line in manifest.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[0].removeprefix('./') == remote_basename + '.tbi':
            matches.append(fields)
    if len(matches) != 1:
        raise ValueError('Publisher manifest lacks one unambiguous upstream index entry')
    fields = matches[0]
    if int(fields[1]) != local_index.stat().st_size or digest(local_index, 'md5') != fields[2].lower():
        raise ValueError('Upstream VCF index differs from the publisher MD5 manifest')
    return fields[2].lower()


def range_probe(url):
    request = urllib.request.Request(url, headers={'Range': 'bytes=0-0', 'Accept-Encoding': 'identity'})
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 206 or not response.headers.get('Content-Range', '').startswith('bytes 0-0/'):
            raise ValueError('Official source does not support bounded HTTP range reads; no full fallback attempted')
        response.read(1)
        return response.headers['Content-Range']


def main(argv=None):
    import pysam
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-root', type=Path, required=True,
                        help='Existing completed index/panel/reference downloads, never a partial full VCF')
    args = parser.parse_args(argv)
    root, source_root = args.output.resolve(), args.reuse_root.resolve()
    if root == source_root:
        raise ValueError('Regional outputs must have their own directory')
    root.mkdir(parents=True, exist_ok=True)
    profile = json.loads((REPOSITORY / 'configs/final_study.json').read_text())
    assets = asset_config(REPOSITORY, profile)
    spec, regions = assets['gsfm'], assets['gsfm']['regions']
    if len(regions) != profile['gsfm']['candidate_loci'] or len(regions) != 180:
        raise ValueError('Use the unchanged frozen 180-region final profile')
    if any(r['chromosome'] != '1' or r['end'] - r['start'] != 10000 for r in regions):
        raise ValueError('Expected the declared chr1 10-kb regions')
    url = spec['vcf_url']
    base = url.rsplit('/', 1)[0]
    urls = {'source_vcf': url, 'source_index': url + '.tbi', 'reference.fa.gz': spec['reference_url'],
            'samples.panel': spec['panel_url'],
            'source_manifest.txt': base + '/20190312_biallelic_SNV_and_INDEL_MANIFEST.txt',
            'source_readme.txt': base + '/20190312_biallelic_SNV_and_INDEL_README.txt'}
    request = {'scope': 'local_public_input_inspection_not_training', 'assembly': spec['assembly'],
               'source_kind': 'official_indexed_regions',
               'strategy': 'official_http_indexed_regions_no_full_fallback', 'urls': urls,
               'frozen_final_profile': profile, 'frozen_final_profile_sha256': stable_hash(profile),
               'requested_regions': regions, 'requested_regions_sha256': stable_hash(regions)}
    frozen = root / 'inspection_request.json'
    if frozen.exists():
        if json.loads(frozen.read_text()) != request:
            raise ValueError('Regional inspection settings changed; use a fresh directory')
    else:
        write_json(frozen, request)
    marker = root / 'download_complete.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        for item in saved['files']:
            if digest(root / item['file']) != item['sha256']:
                raise ValueError('Previously completed regional input changed')
        if (digest(root / 'reference.fa') != saved['fasta_sha256'] or
                digest(root / 'reference.fa.fai') != saved['fasta_index_sha256']):
            raise ValueError('Previously extracted reference changed')
        print('[regional inputs already complete]', root, flush=True)
        return saved

    files = []
    for source_name, target_name, source_url in [
        ('chr1.vcf.gz.tbi', 'source_chr1.vcf.gz.tbi', urls['source_index']),
        ('samples.panel', 'samples.panel', urls['samples.panel']),
        ('reference.fa.gz', 'reference.fa.gz', urls['reference.fa.gz']),
        ('source_manifest.txt', 'source_manifest.txt', urls['source_manifest.txt']),
        ('source_readme.txt', 'source_readme.txt', urls['source_readme.txt']),
    ]:
        files.append(verified_copy(source_root, root, source_name, target_name, source_url))
    source_index = root / 'source_chr1.vcf.gz.tbi'
    source_index_md5 = publisher_index_checksum(root / 'source_manifest.txt', url.rsplit('/', 1)[1], source_index)
    print('[regional upstream index publisher MD5 verified]', source_index_md5, flush=True)

    reference = root / 'reference.fa'
    extraction = root / 'reference_extraction.json'
    compressed_hash = digest(root / 'reference.fa.gz')
    if extraction.exists():
        previous = json.loads(extraction.read_text())
        if previous['compressed_sha256'] != compressed_hash or previous['fasta_sha256'] != digest(reference):
            raise ValueError('Regional reference extraction differs from provenance')
    else:
        partial = root / 'reference.part.fa'
        with gzip.open(root / 'reference.fa.gz', 'rb') as source, partial.open('xb') as target:
            shutil.copyfileobj(source, target, 8 * 1024 * 1024)
        os.replace(partial, reference)
        write_json(extraction, {'compressed_sha256': compressed_hash, 'fasta_sha256': digest(reference)})
    pysam.faidx(str(reference))

    with (root / 'samples.panel').open(newline='') as stream:
        panel = list(csv.DictReader(stream, delimiter='\t'))
    panel_samples = {r['sample'] for r in panel}
    print('[bounded HTTP range probe]', range_probe(url), flush=True)
    started = time.monotonic()
    partial = root / 'chr1.part.vcf.gz'
    if partial.exists() or (root / 'chr1.vcf.gz').exists():
        raise FileExistsError('Uncompleted regional VCF exists; preserve it and choose a fresh output directory')
    region_counts, seen, duplicate_count, last_position = [], set(), 0, -1
    with pysam.VariantFile(url, index_filename=str(source_index)) as remote:
        samples = list(remote.header.samples)
        sample_audit = {'source_samples': len(samples), 'source_unique_samples': len(set(samples)),
                        'phase3_panel_samples': len(panel_samples),
                        'panel_intersect_vcf': len(panel_samples & set(samples)),
                        'panel_samples_missing_in_vcf': sorted(panel_samples - set(samples)),
                        'source_samples_outside_panel': sorted(set(samples) - panel_samples),
                        'source_sample_roster': samples}
        write_json(root / 'source_sample_audit.json', sample_audit)
        print('[source sample audit]', {k: v for k, v in sample_audit.items()
                                        if k != 'source_sample_roster'}, flush=True)
        if len(panel_samples) != 2504 or len(set(samples)) != len(samples) or not panel_samples & set(samples):
            raise ValueError('Official VCF/panel sample roster is invalid or has no shared donors')
        print('[official VCF samples]', len(samples), 'panel_samples', len(panel_samples),
              'extra_source_samples_retained', len(set(samples) - panel_samples), flush=True)
        with pysam.VariantFile(str(partial), 'wz', header=remote.header.copy()) as output:
            for index, region in enumerate(regions):
                n_found = n_written = 0
                for record in remote.fetch(region['chromosome'], region['start'], region['end']):
                    if record.contig != '1':
                        raise ValueError('Unexpected chromosome in remote regional fetch')
                    n_found += 1
                    key = hashlib.sha256(str(record).encode()).digest()
                    if key in seen:
                        duplicate_count += 1
                        continue
                    if record.start < last_position:
                        raise ValueError('Remote regional records are not coordinate-sorted')
                    seen.add(key)
                    output.write(record)
                    last_position = record.start
                    n_written += 1
                region_counts.append({**region, 'records_fetched': n_found, 'records_written': n_written})
                write_json(root / 'regional_progress.json', {'completed_regions': len(region_counts),
                    'total_regions': len(regions), 'records_written': len(seen),
                    'elapsed_seconds': time.monotonic() - started, 'status': 'in_progress'})
                print('[regional fetch]', index + 1, '/', len(regions), region, 'records', n_found,
                      'elapsed_seconds', round(time.monotonic() - started, 1), flush=True)
    pysam.tabix_index(str(partial), preset='vcf', force=False)
    target = root / 'chr1.vcf.gz'
    os.replace(partial, target)
    os.replace(Path(str(partial) + '.tbi'), root / 'chr1.vcf.gz.tbi')
    with pysam.VariantFile(str(target)) as local:
        if list(local.header.samples) != samples:
            raise ValueError('Derived VCF did not preserve all source samples in order')
        if sum(1 for _ in local) != len(seen):
            raise ValueError('Derived VCF record count differs from the regional extraction')
    for name in ('chr1.vcf.gz', 'chr1.vcf.gz.tbi'):
        path = root / name
        files.append({'file': name, 'url': url if name.endswith('.vcf.gz') else None,
                      'bytes': path.stat().st_size, 'sha256': digest(path),
                      'derivation': 'indexed_regional_subset' if name.endswith('.vcf.gz') else 'local_tabix_index'})
    result = {'source_kind': 'official_indexed_regions', 'files': files,
              'publisher_vcf_md5_verified': False, 'publisher_source_index_md5_verified': True,
              'source_index_file': source_index.name, 'source_index_sha256': digest(source_index),
              'source_index_publisher_md5': source_index_md5,
              'source_manifest_file': 'source_manifest.txt', 'source_manifest_sha256': digest(root / 'source_manifest.txt'),
              'source_vcf_url': url, 'source_index_url': url + '.tbi',
              'requested_regions_sha256': stable_hash(regions), 'frozen_final_profile_sha256': stable_hash(profile),
              'derived_vcf_sha256': digest(target), 'records_written': len(seen),
              'duplicate_records_removed': duplicate_count, 'regions': region_counts,
              'samples': samples, 'sample_count': len(samples), 'sample_roster_sha256': stable_hash(samples),
              'phase3_panel_sample_count': len(panel_samples),
              'panel_intersect_vcf': len(panel_samples & set(samples)),
              'panel_samples_missing_in_vcf': sorted(panel_samples - set(samples)),
              'source_samples_outside_panel_retained': sorted(set(samples) - panel_samples),
              'fasta_sha256': digest(reference), 'fasta_index_sha256': digest(root / 'reference.fa.fai'),
              'elapsed_remote_seconds': time.monotonic() - started,
              'scope_limit': 'Official indexed regional extraction; complete upstream VCF publisher MD5 not verified'}
    write_json(marker, result)
    write_json(root / 'regional_progress.json', {'completed_regions': len(regions), 'total_regions': len(regions),
               'records_written': len(seen), 'elapsed_seconds': time.monotonic() - started, 'status': 'completed'})
    print('[official regional inputs complete]', root, 'records', len(seen), flush=True)
    return result


if __name__ == '__main__':
    main()
