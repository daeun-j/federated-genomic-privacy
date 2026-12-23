#!/usr/bin/env python3
"""Audit longer REAL GSFM haplotypes using bounded indexed source reads.

Never concatenate disconnected alleles, mask common bases, truncate sequences,
or relabel a small selected subset as a confirmatory low-FPR cohort.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
from fedgfm_privacy.core import phased_haplotypes, haplotype_cohort
from fedgfm_privacy.core.io import sha256, write_records, write_json

METADATA_URL = ('https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1/'
    'secondary_analyses/hgdp_1kg_v2/metadata_and_qc/gnomad_meta_updated.tsv')
LIST_URL = ('https://storage.googleapis.com/storage/v1/b/gcp-public-data--gnomad/o?'
    + urllib.parse.urlencode({'prefix': 'resources/hgdp_1kg/phased_haplotypes_v2/', 'maxResults': 1000}))


def bounded_fetch(url, maximum=64*1024*1024):
    with urllib.request.urlopen(url, timeout=90) as response:
        data = response.read(maximum + 1)
        if len(data) > maximum:
            raise ValueError('Metadata exceeds declared download cap; no full-data fallback')
        return data


def larger_metadata(output):
    destination = output / 'larger_panel_metadata'
    destination.mkdir(exist_ok=True)
    for name, url in [('gnomad_meta_updated.tsv', METADATA_URL), ('phased_objects.json', LIST_URL)]:
        path = destination / name
        if path.exists():
            saved = json.loads(path.with_suffix(path.suffix + '.source.json').read_text())
            if saved['url'] != url or saved['sha256'] != sha256(path):
                raise ValueError('Larger-panel metadata changed')
        else:
            path.write_bytes(bounded_fetch(url))
            write_json(path.with_suffix(path.suffix + '.source.json'), {'url': url, 'sha256': sha256(path)})
    with (destination / 'gnomad_meta_updated.tsv').open() as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        columns = reader.fieldnames
        records = list(reader)
    objects = json.loads((destination / 'phased_objects.json').read_text())
    relevant = [{k: r.get(k) for k in ['name', 'size', 'md5Hash', 'generation', 'mediaLink']}
                for r in objects.get('items', [])]
    report = {'source_rows_not_independent_people': len(records), 'columns': columns,
        'relatedness_or_duplicate_fields': [c for c in columns if any(v in c.lower() for v in
            ['related', 'duplicate', 'release', 'high_quality', 'sample', 'population'])],
        'phased_objects': relevant, 'unrelated_QC_count_verified': False,
        'phased_actual_input_uniqueness_verified': False, 'training_ready': False,
        'note': 'A larger source candidate, not permission to append related genomes or duplicate 1kGP people to the old panel.'}
    reviewed = [r for r in records if r.get('high_quality') == 'true'
                and r.get('sample_filters.release_related') == 'false'
                and r.get('sample_filters.release_duplicate') == 'false']
    report.update(published_high_quality_nonrelated_nonduplicate_candidates=len(reviewed),
        published_release_rows=sum(r.get('release') == 'true' for r in records),
        filter_scope='Published release flags only; not a new kinship analysis or intersection with every phased BCF sample.',
        minimum_2400_design_still_requires_separate_declared_rebudgeting_and_all_input_QC=True)
    write_records(destination / 'published_unrelated_QC_candidate_roster.csv', [
        {'source_sample_id': r['s'], 'source': r.get('project_meta.project_name'),
         'population': r.get('population_inference.pop'), 'release': r.get('release'),
         'metadata_sha256': sha256(destination / 'gnomad_meta_updated.tsv'),
         'phase_header_intersection_verified': False, 'recruited_for_v4': False} for r in reviewed])
    write_json(destination / 'audit.json', report)
    return report


def run(args):
    import pysam
    profile = json.loads(Path(args.profile).read_text())
    spec = profile['gsfm']
    root, output = Path(args.source_root).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    request = {'profile_sha256': sha256(args.profile), 'reference_span': spec['reference_span'],
        'starts': spec['candidate_starts'], 'chromosome': spec['chromosome'],
        'source_root': str(root), 'model_scores_used': False}
    marker = output / 'request.json'
    if marker.exists() and json.loads(marker.read_text()) != request:
        raise ValueError('Changed v4 GSFM source request; use a new directory')
    write_json(marker, request)
    snapshot = output / 'profile_at_request.json'
    if not snapshot.exists():
        snapshot.write_bytes(Path(args.profile).read_bytes())
    if sha256(snapshot) != request['profile_sha256']:
        raise ValueError('Frozen GSFM v4 profile changed')
    if args.fetch_larger_panel_metadata:
        print('[larger panel metadata only]', flush=True)
        larger_metadata(output)
    if args.metadata_only:
        return
    upstream = json.loads((root / 'inspection_request.json').read_text())['urls']['source_vcf']
    source_marker = json.loads((root / 'download_complete.json').read_text())
    if sha256(root / 'reference.fa') != source_marker['fasta_sha256']:
        raise ValueError('Reference FASTA differs from completed source download')
    for entry in source_marker['files']:
        if entry['file'] in {'source_chr1.vcf.gz.tbi', 'samples.panel'}:
            if sha256(root / entry['file']) != entry['sha256']:
                raise ValueError('Official source index/panel changed')
    local = output / 'regional_32k.vcf.gz'
    download_marker = output / 'regional_download.json'
    if local.exists():
        saved = json.loads(download_marker.read_text())
        if saved['sha256'] != sha256(local) or saved['upstream'] != upstream:
            raise ValueError('Regional v4 VCF changed')
    else:
        probe = urllib.request.Request(upstream, headers={'Range': 'bytes=0-0', 'Accept-Encoding': 'identity'})
        with urllib.request.urlopen(probe, timeout=30) as response:
            if response.status != 206 or not response.headers.get('Content-Range', '').startswith('bytes 0-0/'):
                raise ValueError('Indexed source must support range requests; no full VCF fallback')
            response.read(1)
        partial = output / 'regional_32k.part.vcf.gz'
        if partial.exists():
            raise FileExistsError('Preserve incomplete regional data and choose a fresh output')
        nrecords = 0
        with pysam.VariantFile(upstream, index_filename=str(root / 'source_chr1.vcf.gz.tbi')) as remote:
            with pysam.VariantFile(str(partial), 'wz', header=remote.header) as target:
                for start in spec['candidate_starts']:
                    count = 0
                    for record in remote.fetch(spec['chromosome'], start, start + spec['reference_span']):
                        target.write(record); count += 1; nrecords += 1
                        if nrecords > 200000:
                            raise ValueError('Regional variant count exceeded the bounded v4 request')
                    print('[region]', start, 'variants', count, flush=True)
        partial.rename(local)
        pysam.tabix_index(str(local), preset='vcf', force=False)
        write_json(download_marker, {'upstream': upstream, 'sha256': sha256(local),
            'index_sha256': sha256(str(local) + '.tbi'), 'records': nrecords,
            'full_upstream_VCF_downloaded': False, 'regional_bytes': local.stat().st_size})
    with (root / 'samples.panel').open() as stream:
        population = {r['sample']: r for r in csv.DictReader(stream, delimiter='\t')}
    catalog, locus_reports = [], []
    with pysam.VariantFile(str(local)) as vcf, pysam.FastaFile(str(root / 'reference.fa')) as fasta:
        donors = sorted(set(vcf.header.samples) & set(population))
        for start in spec['candidate_starts']:
            locus = (spec['chromosome'], start, start + spec['reference_span'])
            try:
                actual = phased_haplotypes.reconstruct_locus(vcf, fasta, *locus, donors)
                max_tokens = max(len(s) + spec['single_sequence_special_tokens']
                                 for pair in actual['sequences'] for s in pair)
                if max_tokens > spec['native_context_tokens_hyenadna_small']:
                    raise ValueError('Actual allele + SEP exceeds native HyenaDNA-small context; no truncation allowed')
                for donor, pair in zip(donors, actual['sequences']):
                    for hap, sequence in enumerate(pair):
                        catalog.append({'donor_id': donor, 'site': population[donor]['super_pop'],
                            'chromosome': locus[0], 'start': locus[1], 'end': locus[2],
                            'haplotype': hap, 'sequence_hash': hashlib.sha256(sequence.encode()).hexdigest(),
                            'sequence_length': len(sequence)})
                locus_reports.append({'locus': locus, 'status': 'complete_called_phased_explicit_alleles',
                    'maximum_native_tokens_including_SEP': max_tokens, 'variant_audit': actual['variant_audit']})
                print('[complete real haplotypes]', locus, len(donors), flush=True)
            except ValueError as exc:
                locus_reports.append({'locus': locus, 'status': 'rejected_for_every_donor', 'reason': str(exc)})
                print('[rejected entire locus]', locus, str(exc), flush=True)
    write_records(output / 'actual_haplotype_hash_catalog.csv', catalog)
    clean_loci = [r for r in locus_reports if r['status'].startswith('complete')]
    result = {'profile': profile['profile'], 'source_donors': len(donors),
        'required_six_role_donors': sum(profile['role_counts'].values()),
        'source_total_alone_sufficient': len(donors) >= sum(profile['role_counts'].values()),
        'complete_32k_loci': len(clean_loci), 'locus_reports': locus_reports,
        'roles_assigned': False, 'training_ready': False, 'native_forward_verified': False,
        'source_relatedness_review_completed': False,
        'actual_source_indels_preserved': True, 'truncation_or_synthetic_sequence_used': False}
    if len(clean_loci) >= 2:
        selected, loci, search = haplotype_cohort.select_strict_pair(catalog,
            block_starts=[10000000,90000000,170000000], seed=profile['query_seed'],
            minimum_site_donors=10, time_limit=args.pair_time_limit,
            progress=lambda r: print('[source-only strict pair]', r['donors'], r['ancestry_counts'], flush=True))
        write_json(output / 'strict_pair_search.json', search)
        result.update(strict_candidate_donors=len(selected), strict_candidate_loci=[list(l) for l in loci],
            strict_ancestries=dict(Counter(population[d]['super_pop'] for d in selected)),
            strict_exact_cross_donor_input_duplicates=0,
            status='longer_real_input_audited_low_FPR_recruitment_gate_not_met')
        write_records(output / 'strict_source_candidate_roster.csv', [
            {'donor_id': d, 'ancestry': population[d]['super_pop'],
             'population': population[d]['pop'], 'roles_assigned': False} for d in selected])
        # A small raw sensitivity dataset is useful, but has no fabricated final
        # labels or claim of low-FPR readiness.
        with pysam.VariantFile(str(local)) as vcf, pysam.FastaFile(str(root / 'reference.fa')) as fasta:
            def sequences():
                for locus in loci:
                    actual = phased_haplotypes.reconstruct_locus(vcf, fasta, *locus, selected)
                    for d, pair in zip(selected, actual['sequences']):
                        for hap, sequence in enumerate(pair):
                            yield {'family': 'GSFM', 'donor_id': d, 'site': population[d]['super_pop'],
                                'chromosome': locus[0], 'start': locus[1], 'end': locus[2], 'haplotype': hap,
                                'sequence': sequence, 'reference_sequence': actual['reference_sequence'],
                                'sequence_hash': hashlib.sha256(sequence.encode()).hexdigest(),
                                'assembly': 'GRCh38', 'membership_role': None, 'actual_training_exposures': None}
            write_records(output / 'strict_raw_sensitivity_candidates.jsonl.gz', sequences())
    else:
        result['status'] = 'blocked_insufficient_complete_common_32k_loci'
    result['artifact_sha256'] = {p.name: sha256(p) for p in output.iterdir()
                                if p.is_file() and p.name != 'feasibility.json'}
    write_json(output / 'feasibility.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'locus_reports', 'artifact_sha256'}}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', default=str(REPO / 'configs/donor_cohort.json'))
    p.add_argument('--source-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--pair-time-limit', type=float, default=2.)
    p.add_argument('--fetch-larger-panel-metadata', action='store_true')
    p.add_argument('--metadata-only', action='store_true')
    run(p.parse_args())


if __name__ == '__main__':
    main()
