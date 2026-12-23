"""Donor splits, candidate identities, exact deduplication, and dataset statistics."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict

import numpy as np

ROLES = ('train', 'holdout', 'validation', 'shadow_train', 'shadow_holdout')
MISSING = {'', 'nan', 'none', 'unknown', 'na', 'n/a', 'not reported'}


def donor_id(value):
    value = str(value).strip()
    if value.lower() in MISSING:
        raise ValueError('Missing donor identity: cell IDs or batch IDs cannot substitute for a donor ID')
    return value


def candidate_hash(row):
    if row.get('sequence') is not None:
        content = str(row['sequence']).upper().encode('ascii')
    elif row.get('profile_hash'):
        return str(row['profile_hash'])
    elif row.get('features') is not None:
        content = np.asarray(row['features'], dtype='<f8').tobytes()
    else:
        raise ValueError('Candidate requires sequence, features, or an exact profile_hash')
    return hashlib.sha256(content).hexdigest()


def normalize(rows):
    result, seen_ids = [], set()
    for original in rows:
        row = dict(original)
        row['donor_id'] = donor_id(row.get('donor_id', row.get('sample', '')))
        row['site'] = str(row.get('site', row.get('client', ''))).strip()
        if not row['site']:
            raise ValueError('Each candidate must declare site/client')
        row['family'] = str(row.get('family', 'GSFM' if 'sequence' in row else 'GEFM')).upper()
        if row['family'] not in {'GSFM', 'GEFM'}:
            raise ValueError('family must be GSFM or GEFM')
        row['sequence_hash'] = candidate_hash(row)
        if 'candidate_id' not in row:
            key = (row['site'], row['donor_id'], row.get('chromosome'), row.get('start'),
                   row.get('end'), row.get('haplotype'), row.get('cell_id'), row['sequence_hash'])
            row['candidate_id'] = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]
        if row['candidate_id'] in seen_ids:
            raise ValueError(f"Duplicate candidate_id: {row['candidate_id']}")
        seen_ids.add(row['candidate_id'])
        result.append(row)
    return result


def assign_donor_splits(rows, *, seed=42, fractions=(0.5, 0.2, 0.1, 0.1, 0.1)):
    """Keep each donor in exactly one role, including donors present in several sites."""
    if len(fractions) != len(ROLES) or any(f <= 0 for f in fractions) or not math.isclose(sum(fractions), 1):
        raise ValueError('Provide five positive split fractions summing to one')
    rows = normalize(rows)
    sites_by_donor = defaultdict(set)
    for row in rows:
        sites_by_donor[row['donor_id']].add(row['site'])
    strata = defaultdict(list)
    for donor, sites in sites_by_donor.items():
        strata[tuple(sorted(sites))].append(donor)
    rng, assignments = np.random.default_rng(seed), {}
    for sites, donors in sorted(strata.items()):
        donors = sorted(donors)
        if len(donors) < len(ROLES):
            raise ValueError(f'{sites}: need at least five distinct donors for train/holdout/validation/shadow roles')
        rng.shuffle(donors)
        counts = np.ones(len(ROLES), dtype=int)
        extra = len(donors) - len(ROLES)
        allocation = extra * np.asarray(fractions)
        counts += np.floor(allocation).astype(int)
        for i in np.argsort(-(allocation % 1))[:len(donors) - int(counts.sum())]:
            counts[i] += 1
        offset = 0
        for role, count in zip(ROLES, counts):
            for donor in donors[offset:offset + count]:
                assignments[donor] = role
            offset += count
    return [{**row, 'split': assignments[row['donor_id']],
             'member': int(assignments[row['donor_id']] in {'train', 'shadow_train'})}
            for row in rows]


def deduplicate(rows, *, policy='label_blind'):
    """Exclude cross-donor content without consulting membership roles.

    Shared content is removed from ALL donors, including overlapping individual
    cells in different probes. Keep one copy within a donor. The historical
    training-first policy is explicit and is not the integrated primary protocol.
    """
    if policy not in {'label_blind', 'training_first'}:
        raise ValueError('Unknown deduplication policy')
    if policy == 'label_blind':
        owners = defaultdict(set)
        for row in rows:
            for digest in [row['sequence_hash']] + ['cell:' + h for h in row.get('cell_profile_hashes', [])]:
                owners[digest].add(row['donor_id'])
        kept, removed, seen = [], [], set()
        for row in sorted(rows, key=lambda r: r['candidate_id']):
            digests = [row['sequence_hash']] + ['cell:' + h for h in row.get('cell_profile_hashes', [])]
            shared = any(len(owners[h]) > 1 for h in digests)
            repeated = any((row['donor_id'], h) in seen for h in digests) or len(digests) != len(set(digests))
            if shared or repeated:
                removed.append({'candidate_id': row['candidate_id'], 'donor_id': row['donor_id'],
                                'site': row['site'], 'split': row['split'],
                                'reason': 'cross_donor_exact_content' if shared else 'within_donor_duplicate',
                                'policy': policy})
            else:
                kept.append(row)
                seen.update((row['donor_id'], h) for h in digests)
        validate_splits(kept)
        return kept, removed
    role_rank = {role: i for i, role in enumerate(ROLES)}
    kept, removed, seen, seen_cells = [], [], {}, {}
    for row in sorted(rows, key=lambda r: (role_rank[r['split']], r['candidate_id'])):
        digest = row['sequence_hash']
        cell_hashes = row.get('cell_profile_hashes', [])
        duplicate_cell = next((h for h in cell_hashes if h in seen_cells), None)
        if digest in seen or duplicate_cell is not None or len(set(cell_hashes)) != len(cell_hashes):
            original = seen.get(digest) or seen_cells.get(duplicate_cell) or row
            removed.append({'candidate_id': row['candidate_id'], 'donor_id': row['donor_id'],
                            'site': row['site'], 'split': row['split'],
                            'duplicate_of': original['candidate_id'],
                            'reason': 'exact_cell_overlap' if cell_hashes else 'exact_sequence_overlap',
                            'cross_split': row['split'] != original['split']})
        else:
            seen[digest] = row
            for cell_hash in cell_hashes:
                seen_cells[cell_hash] = row
            kept.append(row)
    validate_splits(kept)
    return kept, removed


def validate_splits(rows):
    donor_roles, content_roles, ids = defaultdict(set), defaultdict(set), set()
    for row in rows:
        if row.get('profile') == 'donor_membership_v4':
            raise ValueError('V4 requires explicit six-role/calibration and native-context support; the legacy five-role driver is not a v4 consumer')
        if row['split'] not in ROLES:
            raise ValueError(f"Unexpected role: {row['split']}")
        if row['candidate_id'] in ids:
            raise ValueError('Repeated candidate ID')
        ids.add(row['candidate_id'])
        donor_roles[row['donor_id']].add(row['split'])
        content_roles[row['sequence_hash']].add(row['split'])
        for cell_hash in row.get('cell_profile_hashes', []):
            content_roles['cell:' + cell_hash].add(row['split'])
    if any(len(roles) > 1 for roles in donor_roles.values()):
        raise ValueError('Donor crosses train/holdout/validation/shadow roles')
    if any(len(roles) > 1 for roles in content_roles.values()):
        raise ValueError('Exact duplicate content crosses roles; deduplicate before training')


def dataset_statistics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'], row['site'], row['split']].append(row)
    result = []
    for (family, site, split), group in sorted(groups.items()):
        donors = Counter(r['donor_id'] for r in group)
        result.append({'family': family, 'site': site, 'split': split,
                       'donors': len(donors), 'candidate_units': len(group),
                       'unique_content': len({r['sequence_hash'] for r in group}),
                       'cells': sum(int(r.get('n_cells', 1 if family == 'GEFM' else 0)) for r in group),
                       'haplotypes': len({(r['donor_id'], r.get('haplotype')) for r in group}) if family == 'GSFM' else 0,
                       'loci': len({(r.get('chromosome'), r.get('start'), r.get('end')) for r in group}) if family == 'GSFM' else 0,
                       'min_units_per_donor': min(donors.values()),
                       'median_units_per_donor': float(np.median(list(donors.values()))),
                       'max_units_per_donor': max(donors.values()),
                       'mean_nonreference_snps': float(np.mean([r['nonreference_snp_count'] for r in group]))
                       if all('nonreference_snp_count' in r for r in group) else None,
                       'empirical_fpr_resolution': 1 / len(group) if split == 'holdout' else None,
                       'donor_fpr_resolution': 1 / len(donors) if split == 'holdout' else None})
    return result


def nonoverlapping_windows(rows):
    """Choose a common nonoverlapping coordinate set, independently of membership."""
    by_chrom, selected = defaultdict(set), set()
    for r in rows:
        by_chrom[str(r['chromosome'])].add((int(r['start']), int(r['end'])))
    for chrom, intervals in sorted(by_chrom.items()):
        last_end = -1
        for start, end in sorted(intervals):
            if start >= last_end:
                selected.add((chrom, start, end))
                last_end = end
    return [r for r in rows if (str(r['chromosome']), int(r['start']), int(r['end'])) in selected]


def sequence_controls(rows, *, seed=42, replacement_pool=None, match_population=False):
    """Paired reference replacement and other-donor haplotype replacement controls."""
    rng, by_locus, result = np.random.default_rng(seed), defaultdict(list), []
    pool = rows if replacement_pool is None else replacement_pool
    for r in pool:
        by_locus[r['site'], str(r['chromosome']), int(r['start']), int(r['end'])].append(r)
    for row in rows:
        if not row.get('reference_sequence'):
            raise ValueError('Reference controls require reference_sequence from the matched FASTA window')
        base = {**row, 'paired_candidate_id': row['candidate_id']}
        result.append({**base, 'candidate_id': row['candidate_id'] + ':reference',
                       'control': 'reference', 'sequence': row['reference_sequence']})
        key = row['site'], str(row['chromosome']), int(row['start']), int(row['end'])
        others = [r for r in by_locus[key] if r['donor_id'] != row['donor_id']
                  and (not match_population or r.get('population') == row.get('population'))
                  and (not match_population or r.get('haplotype') == row.get('haplotype'))
                  and (match_population or len(r['sequence']) == len(row['sequence']))]
        if others:
            other = others[int(rng.integers(len(others)))]
            result.append({**base, 'candidate_id': row['candidate_id'] + ':swap',
                           'control': 'donor_haplotype_swap', 'sequence': other['sequence'],
                           'replacement_donor_id': other['donor_id'],
                           'replacement_split': other.get('split', 'unknown'),
                           'replacement_member': other.get('member'),
                           'population_matched':match_population,
                           'replacement_policy': 'explicit_pool' if replacement_pool is not None else 'legacy_all_candidates',
                           'interpretation': 'paired_score_control_not_new_membership_label'})
    return result


def fixed_queries(rows, *, loci=10, probes=4, seed=42, locus_selection='seeded'):
    """Select common GSFM loci or a fixed number of GEFM probes per donor.

    This selects evaluation units only; it never reduces the training corpus.
    A donor lacking any selected locus/probe budget is excluded and reported.
    Loci are selected without labels; no class-specific fallback is allowed.
    """
    if loci < 1 or probes < 1:
        raise ValueError('Query budgets must be positive')
    rng = np.random.default_rng(seed)
    groups, locus_pool = defaultdict(list), set()
    for row in rows:
        groups[row['family'], row['site'], row['donor_id']].append(row)
        if row['family'] == 'GSFM':
            locus_pool.add((str(row['chromosome']), int(row['start']), int(row['end'])))
    ordered = sorted(locus_pool)
    rng.shuffle(ordered)
    if locus_selection not in {'seeded', 'most_complete'}:
        raise ValueError('Unknown locus selection policy')
    if locus_selection == 'most_complete':
        coverage = defaultdict(set)
        for row in rows:
            if row['family'] == 'GSFM':
                key = str(row['chromosome']), int(row['start']), int(row['end'])
                coverage[key].add(row['donor_id'])
        ordered.sort(key=lambda key: -len(coverage[key]))
    if ordered and len(ordered) < loci:
        raise ValueError('Fewer distinct loci than requested query budget')
    selected_loci = set(ordered[:loci])
    kept, exclusions = [], []
    for (family, site, donor), group in sorted(groups.items()):
        if family == 'GSFM':
            by_locus = defaultdict(list)
            for row in group:
                key = str(row['chromosome']), int(row['start']), int(row['end'])
                if key in selected_loci:
                    by_locus[key].append(row)
            valid = set(by_locus) == selected_loci
            chosen = [r for key in sorted(by_locus) for r in by_locus[key]]
        else:
            sizes = {int(r.get('n_cells', 0)) for r in group}
            if len(sizes) != 1:
                raise ValueError('GEFM probes must have one fixed cell count')
            valid = len(group) >= probes
            chosen = sorted(group, key=lambda r: hashlib.sha256(f"{seed}:{r['candidate_id']}".encode()).hexdigest())[:probes]
        if valid:
            kept.extend(chosen)
        else:
            exclusions.append({'family': family, 'site': site, 'donor_id': donor,
                               'split': group[0]['split'], 'reason': 'insufficient_fixed_query_coverage'})
    if not kept:
        raise ValueError('No donors satisfy the fixed query budget; reduce it before freezing the protocol')
    return kept, exclusions, {'loci': sorted(selected_loci), 'probes_per_donor': probes,
                              'seed': seed, 'selection': 'membership_blind_fixed_budget',
                              'locus_selection': locus_selection,
                              'not_a_training_manifest': True}


def nested_training_subset(rows, fraction, *, seed=42, roles=('train',), validator=None):
    if not 0 < fraction <= 1:
        raise ValueError('Training fraction must be in (0,1]')
    if not roles or not set(roles) <= {'train', 'shadow_train'}:
        raise ValueError('Only training roles can be subsampled')
    by_site, selected = defaultdict(set), set()
    for row in rows:
        if row['split'] in roles:
            by_site[row['split'], row['site']].add(row['donor_id'])
    for (role, site), donors in sorted(by_site.items()):
        order = sorted(donors, key=lambda d: hashlib.sha256(f'{seed}:{site}:{d}'.encode()).hexdigest())
        selected.update(order[:max(1, int(math.ceil(len(order) * fraction)))])
    result = [r for r in rows if r['split'] not in roles or r['donor_id'] in selected]
    (validator or validate_splits)(result)
    return result


def identity_audit(rows, *, max_pairs=1000, seed=42):
    """Estimate identity only for same-site, same-locus train/holdout pairs."""
    groups, result = defaultdict(lambda: defaultdict(list)), []
    for r in rows:
        if r.get('sequence') and r['split'] in {'train', 'holdout'}:
            key = r['site'], str(r['chromosome']), int(r['start']), int(r['end'])
            groups[key][r['split']].append(r)
    rng = np.random.default_rng(seed)
    for key, pools in sorted(groups.items()):
        if not pools['train'] or not pools['holdout']:
            continue
        for _ in range(min(max_pairs, len(pools['train']) * len(pools['holdout']))):
            left = pools['train'][int(rng.integers(len(pools['train'])))]['sequence']
            right = pools['holdout'][int(rng.integers(len(pools['holdout'])))]['sequence']
            if len(left) != len(right):
                continue
            result.append({'site': key[0], 'chromosome': key[1], 'start': key[2], 'end': key[3],
                           'identity': sum(a == b for a, b in zip(left, right)) / len(left)})
    return result
