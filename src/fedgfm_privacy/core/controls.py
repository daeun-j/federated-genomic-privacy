"""Quantitative controls for locus confounding and individual-variant attribution."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def paired_control_differences(original, controls, *, repeats=1000, seed=42):
    keys = ('seed', 'round', 'attack', 'site', 'candidate_id')
    index = {}
    for row in original:
        key = tuple(str(row.get(k, '')) for k in keys)
        if key in index:
            raise ValueError('Paired controls require one backbone/defense setting without duplicate score rows')
        index[key] = row
    groups = defaultdict(list)
    for row in controls:
        key = tuple(str(row.get(k, '')) if k != 'candidate_id' else str(row['paired_candidate_id']) for k in keys)
        if key not in index:
            raise ValueError('Control has no paired original score')
        source = index[key]
        if source['donor_id'] != row['donor_id']:
            raise ValueError('Control donor metadata does not match original')
        group_key = row['control'], row['attack'], row['round'], row['site']
        groups[group_key].append({**source, 'score': float(row['score']) - float(source['score'])})
    result, rng = [], np.random.default_rng(seed)
    from .statistics import donor_scores, resample_clusters
    def mean_delta(values):
        by_seed = defaultdict(list)
        for r in values:
            by_seed[str(r['seed'])].append(float(r['score']))
        return float(np.mean([np.mean(v) for v in by_seed.values()]))
    for key, records in groups.items():
        donors = donor_scores(records)
        draws = [mean_delta(resample_clusters(donors, rng)) for _ in range(repeats)]
        ci = np.quantile(draws, [.025, .975])
        result.append(dict(zip(('control', 'attack', 'round', 'site'), key)) |
                      {'mean_control_minus_original_score': mean_delta(donors),
                       'ci_low': float(ci[0]), 'ci_high': float(ci[1]),
                       'n_donors': len({r['donor_id'] for r in donors}),
                       'uncertainty': 'paired_crossed_seed_donor',
                       'interpretation': 'paired_score_change_only_not_a_donor_privacy_guarantee'})
    return result


def allele_frequency_audit(config):
    """Compute actual allele frequencies on common biallelic SNPs, without resampling profiles."""
    import pysam
    from ..data.gsfm import read_superpopulation_panel
    clients = config.get('donors_by_site') or read_superpopulation_panel(config['panel'])
    records, pairwise = [], defaultdict(list)
    with pysam.VariantFile(config['vcf']) as vcf:
        for region in config['regions']:
            chrom = str(region['chromosome'])
            for record in vcf.fetch(chrom, int(region['start']), int(region['end'])):
                if len(record.alleles) != 2 or any(len(a) != 1 for a in record.alleles):
                    continue
                frequencies = {}
                for site, donors in clients.items():
                    alleles = [a for d in donors for a in (record.samples[d].get('GT') or ()) if a is not None]
                    if not alleles:
                        raise ValueError(f'No callable alleles for {site} at {record.pos}')
                    af = sum(a == 1 for a in alleles) / len(alleles)
                    frequencies[site] = af
                    records.append({'site': site, 'chromosome': chrom, 'position_1based': record.pos,
                                    'ref': record.ref, 'alt': record.alts[0], 'alt_allele_frequency': af,
                                    'callable_alleles': len(alleles), 'donors_declared': len(donors)})
                sites = sorted(frequencies)
                for i, left in enumerate(sites):
                    for right in sites[i + 1:]:
                        pairwise[left, right].append(abs(frequencies[left] - frequencies[right]))
    summaries = [{'site_a': a, 'site_b': b, 'mean_absolute_allele_frequency_difference': float(np.mean(v)),
                  'n_common_biallelic_snps': len(v), 'bootstrap_resampled_profiles': False}
                 for (a, b), v in sorted(pairwise.items())]
    return records, summaries
