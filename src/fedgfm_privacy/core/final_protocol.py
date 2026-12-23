"""Predeclared final-study cohort, exact donor splits and immutable safety gates."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import ROLES, deduplicate, validate_splits, dataset_statistics
from .io import read_records, iter_records, write_records, write_json, sha256


def order_key(value, seed=42):
    return hashlib.sha256(f'{seed}:{value}'.encode()).hexdigest()


def allocate(total, capacities):
    if total < 0 or total > sum(capacities.values()):
        raise ValueError('Donor quota exceeds available independent donors')
    if not sum(capacities.values()):
        return {s: 0 for s in capacities}
    shares = {s: total * n / sum(capacities.values()) for s, n in capacities.items()}
    counts = {s: int(np.floor(v)) for s, v in shares.items()}
    for s in sorted(capacities, key=lambda s: (-(shares[s] - counts[s]), s))[:total-sum(counts.values())]:
        counts[s] += 1
    return counts


def exact_split(rows, quotas, *, seed=42, minimum_site=0):
    """Choose a label-blind fixed cohort, with matched target/shadow train counts."""
    if set(quotas) != set(ROLES) or any(int(n) < 1 for n in quotas.values()):
        raise ValueError('Provide positive exact quotas for all five roles')
    if quotas['train'] != quotas['shadow_train']:
        raise ValueError('Final target/shadow training donor counts must match')
    donor_sites, by_site = defaultdict(set), defaultdict(set)
    for r in rows:
        donor_sites[r['donor_id']].add(r['site'])
        by_site[r['site']].add(r['donor_id'])
    if any(len(sites) != 1 for sites in donor_sites.values()):
        raise ValueError('Final cohort must assign each canonical donor to one site only')
    if any(len(d) < minimum_site for d in by_site.values()):
        raise ValueError('A site has insufficient eligible donors after query/dedup checks')
    chosen_counts = allocate(sum(quotas.values()) - minimum_site * len(by_site),
                             {s: len(d) - minimum_site for s, d in by_site.items()})
    chosen_counts = {s: n + minimum_site for s, n in chosen_counts.items()}
    roster = {s: sorted(d, key=lambda d: order_key('cohort:' + d, seed))[:chosen_counts[s]] for s, d in by_site.items()}
    remaining = dict(chosen_counts)
    training = allocate(quotas['train'], remaining)
    if any(2 * training[s] > remaining[s] for s in remaining):
        raise ValueError('Insufficient site capacity for matched training pools')
    counts = {'train': training, 'shadow_train': dict(training)}
    remaining = {s: n - 2 * training[s] for s, n in remaining.items()}
    for role in ('holdout', 'shadow_holdout', 'validation'):
        counts[role] = allocate(quotas[role], remaining)
        remaining = {s: n - counts[role][s] for s, n in remaining.items()}
    assignment = {}
    for site, donors in sorted(roster.items()):
        donors.sort(key=lambda d: order_key('roles:' + d, seed))
        offset = 0
        for role in ROLES:
            n = counts[role][site]
            for donor in donors[offset:offset+n]:
                assignment[donor] = role
            offset += n
    result = [{**r, 'split': assignment[r['donor_id']],
               'member': int(assignment[r['donor_id']] in {'train', 'shadow_train'})}
              for r in rows if r['donor_id'] in assignment]
    validate_splits(result)
    return result


def common_loci(catalog, spec, *, seed=42):
    """Greedy intersection search over strict-deduplicated, label-blind candidates."""
    coverage, groups = defaultdict(set), {}
    starts = spec['block_starts']
    for r in catalog:
        locus = str(r['chromosome']), int(r['start']), int(r['end'])
        coverage[locus].add(r['donor_id'])
        groups[locus] = max((i for i, start in enumerate(starts) if int(r['start']) >= start), default=0)
    eligible = {r['donor_id'] for r in catalog}
    selected, used_groups = [], set()
    for index in range(spec['query_loci']):
        require_new = len(used_groups) < spec['query_blocks']
        candidates = [l for l in coverage if l not in selected and (not require_new or groups[l] not in used_groups)]
        if not candidates:
            raise ValueError('Predeclared search lacks the required number of query loci/blocks')
        best = min(candidates, key=lambda l: (-len(eligible & coverage[l]), order_key(l, seed)))
        selected.append(best)
        eligible &= coverage[best]
        used_groups.add(groups[best])
    return selected, eligible


def prepare_final(family, raw, output, profile):
    output = Path(output)
    profile_hash = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    marker = output / 'final_preparation.json'
    if (output / 'candidates.jsonl.gz').exists():
        previous = json.loads(marker.read_text()) if marker.exists() else {}
        expected = {'raw_sha256': sha256(raw), 'profile_sha256': profile_hash,
                    'manifest_sha256': sha256(output / 'candidates.jsonl.gz'),
                    'query_sha256': sha256(output / 'query/queries.jsonl.gz') if (output / 'query/queries.jsonl.gz').exists() else None}
        if any(previous.get(k) != v for k, v in expected.items()):
            raise FileExistsError('Final dataset is incomplete or changed; use a new work root')
        return json.loads((output / 'cohort_feasibility.json').read_text())
    if family == 'GSFM':
        fields = ('family', 'candidate_id', 'donor_id', 'site', 'sequence_hash', 'chromosome', 'start', 'end', 'haplotype')
        rows = [{k: r[k] for k in fields} for r in iter_records(raw)]
    else:
        rows = read_records(raw)
    rows = [{**r, 'split': 'train', 'member': 1} for r in rows]
    kept, removed = deduplicate(rows, policy='label_blind')
    write_records(output / 'deduplication.csv', removed)
    if family == 'GSFM':
        try:
            loci, eligible = common_loci(kept, profile['gsfm'], seed=profile['seed'])
        except ValueError as exc:
            write_json(output / 'cohort_feasibility.json', {'family': family, 'status': 'blocked_query_locus_search',
                'reason': str(exc), 'required_cohort': sum(profile['role_counts'].values()),
                'eligible_donors_with_full_budget': 0, 'no_query_budget_reduction': True})
            raise
        grouped = defaultdict(list)
        for r in kept:
            locus = str(r['chromosome']), int(r['start']), int(r['end'])
            if r['donor_id'] in eligible and locus in loci:
                grouped[r['donor_id'], locus].append(r)
        kept = [min(v, key=lambda r: order_key(r['candidate_id'], profile['seed'])) for v in grouped.values()]
    else:
        loci = []
        counts = Counter(r['donor_id'] for r in kept)
        eligible = {d for d, n in counts.items() if n >= profile['gefm']['query_probes']}
        kept = [r for r in kept if r['donor_id'] in eligible]
    report = {'family': family, 'eligible_independent_donors': len(eligible), 'required_cohort': sum(profile['role_counts'].values()),
              'selected_loci': loci, 'selection_before_membership_assignment': True,
              'deduplication': 'strict_cross_donor_content_exclusion', 'search': 'predeclared_greedy_not_exhaustive'}
    write_json(output / 'cohort_feasibility.json', report)
    if len(eligible) < report['required_cohort']:
        raise ValueError(f'{family}: only {len(eligible)} donors survive fixed query coverage; need {report["required_cohort"]}. See cohort_feasibility.json; no budget reduction or cell/window substitution was made.')
    if family == 'GEFM' and profile['gefm'].get('split_strata'):
        from .review_workflow import stratified_roles
        assigned, split_report = stratified_roles(kept, profile)
        write_json(output / 'stratified_split.json', split_report)
    else:
        assigned = exact_split(kept, profile['role_counts'], seed=profile['seed'], minimum_site=profile['minimum_donors_per_site'])
    if family == 'GSFM':
        metadata = {r['candidate_id']: r for r in assigned}
        assigned = [{**r, 'split': metadata[r['candidate_id']]['split'], 'member': metadata[r['candidate_id']]['member']}
                    for r in iter_records(raw) if r['candidate_id'] in metadata]
        queries = assigned
    else:
        grouped = defaultdict(list)
        for r in assigned:
            grouped[r['donor_id']].append(r)
        queries = [r for v in grouped.values() for r in sorted(v, key=lambda r: order_key(r['candidate_id'], profile['seed']))[:profile['gefm']['query_probes']]]
    validate_splits(assigned)
    write_records(output / 'candidates.jsonl.gz', assigned)
    write_records(output / 'query/queries.jsonl.gz', queries)
    write_records(output / 'dataset_statistics.csv', dataset_statistics(assigned))
    write_records(output / 'query/query_statistics.csv', dataset_statistics(queries))
    write_records(output / 'candidate_roster.jsonl', [
        {'site': site, 'donor_id': donor} for site, donor in sorted({(r['site'], r['donor_id']) for r in assigned})])
    write_json(output / 'query/query_protocol.json', {**report, 'query_loci': len(loci),
               'haplotypes_per_locus': 1 if family == 'GSFM' else None,
               'query_probes': profile['gefm']['query_probes'] if family == 'GEFM' else None})
    write_json(marker, {'raw_sha256': sha256(raw), 'profile_sha256': profile_hash,
                       'manifest_sha256': sha256(output / 'candidates.jsonl.gz'),
                       'query_sha256': sha256(output / 'query/queries.jsonl.gz')})
    return report


def _checked_queries(rows, queries):
    """Do not let a query export invent, alter, or repeat manifest candidates."""
    originals = {r['candidate_id']: r for r in rows}
    seen, checked, issues = set(), [], []
    required = ('family', 'donor_id', 'site', 'split', 'member', 'sequence_hash')
    content = ('sequence', 'profile_hash', 'chromosome', 'start', 'end', 'haplotype',
               'assembly', 'n_cells', 'h5ad_path', 'cell_indices', 'cell_ids',
               'cell_profile_hashes', 'features')
    for query in queries:
        candidate = query.get('candidate_id')
        if candidate in seen:
            issues.append('Query manifest contains duplicate candidate IDs')
            continue
        seen.add(candidate)
        original = originals.get(candidate)
        if original is None:
            issues.append('Query manifest contains unknown candidate IDs')
            continue
        if any(k not in query or k not in original or str(query[k]) != str(original[k])
               for k in required):
            issues.append('Query metadata or sequence hash differs from the training manifest')
            continue
        if any((k in query) != (k in original) or query.get(k) != original.get(k)
               for k in content):
            issues.append('Query content or coordinates differ from the training manifest')
            continue
        checked.append(original)
    return checked, issues


def _gsfm_query_issues(queries, spec):
    """Validate actual loci, sequence spans, and declared block coverage."""
    issues, by_donor = [], defaultdict(list)
    width = spec.get('window_size')
    expected = int(spec['query_loci'])
    haplotypes = int(spec.get('query_haplotypes_per_locus', 1))
    block_starts = sorted(set(int(s) for s in spec.get('block_starts', [])))
    expected_blocks = int(spec.get('query_blocks', 1))
    allowed = None
    if block_starts and 'candidate_loci' in spec and 'candidate_spacing' in spec:
        n_candidates = int(spec['candidate_loci'])
        spacing = int(spec['candidate_spacing'])
        if n_candidates % len(block_starts) or spacing < 1:
            issues.append('Invalid predeclared GSFM candidate grid')
            allowed = {}
        else:
            allowed = {start + j * spacing: block for block, start in enumerate(block_starts)
                       for j in range(n_candidates // len(block_starts))}
    for row in queries:
        try:
            chrom, start, end = str(row['chromosome']), int(row['start']), int(row['end'])
            haplotype = int(row['haplotype'])
        except (KeyError, ValueError, TypeError):
            issues.append('GSFM query lacks valid coordinates or haplotype identity')
            continue
        if start < 0 or end <= start or haplotype not in (0, 1):
            issues.append('GSFM query has invalid coordinates or haplotype identity')
        if width is not None and end - start != int(width):
            issues.append('GSFM query coordinate length differs from the frozen window size')
        if row.get('sequence') is not None:
            sequence = str(row['sequence']).upper()
            if len(sequence) != end - start:
                issues.append('GSFM query sequence length differs from its coordinates')
            try:
                digest = hashlib.sha256(sequence.encode('ascii')).hexdigest()
            except UnicodeEncodeError:
                digest = None
            if digest != row['sequence_hash']:
                issues.append('GSFM query sequence does not match its content hash')
        if allowed is not None:
            block = allowed.get(start)
            if block is None or chrom.removeprefix('chr') != str(spec.get('chromosome', '1')).removeprefix('chr'):
                issues.append('GSFM query lies outside the predeclared candidate windows')
        else:
            block = next((i for i in range(len(block_starts) - 1, -1, -1)
                          if start >= block_starts[i]), None)
        by_donor[row['donor_id']].append(((chrom, start, end), haplotype, block))
    for donor_queries in by_donor.values():
        loci = {locus for locus, _, _ in donor_queries}
        if len(loci) != expected:
            issues.append('GSFM distinct query locus count differs from the frozen protocol')
        counts = Counter(locus for locus, _, _ in donor_queries)
        if set(counts.values()) != {haplotypes}:
            issues.append('GSFM query haplotype count per locus differs from the frozen protocol')
        blocks = {block for _, _, block in donor_queries if block is not None}
        if len(blocks) < expected_blocks:
            issues.append('GSFM query loci do not cover the predeclared number of blocks')
        intervals = sorted(loci)
        if any(chrom == next_chrom and next_start < end
               for (chrom, _, end), (next_chrom, next_start, _) in zip(intervals, intervals[1:])):
            issues.append('GSFM query windows overlap within a donor')
    return issues


def final_gate(config, *, rows=None, queries=None):
    rows = read_records(config['manifest']) if rows is None else rows
    queries = read_records(config['query_manifest']) if queries is None else queries
    if not rows:
        return {'status': 'blocked', 'blocking_issues': ['Final training manifest is empty']}
    validate_splits(rows)
    queries, issues = _checked_queries(rows, queries)
    policy = config['final_policy']
    donors, sites = defaultdict(set), defaultdict(set)
    for r in rows:
        sites[r['site']].add(r['donor_id'])
    for r in queries:
        donors[r['split']].add(r['donor_id'])
    for role, minimum in (('holdout', policy['minimum_nonmembers']), ('shadow_holdout', policy['role_counts']['shadow_holdout']),
                          ('train', policy['minimum_queried_members']), ('shadow_train', policy['minimum_queried_members'])):
        if len(donors[role]) < minimum:
            issues.append(f'{role}: {len(donors[role])} queried donors < {minimum}')
    minimum_site = policy['minimum_donors_per_site'] if float(config.get('training_donor_fraction', 1.)) == 1. else 1
    if any(len(d) < minimum_site for d in sites.values()):
        issues.append('A site has fewer than the predeclared total donors')
    budgets, loci = Counter(), defaultdict(set)
    for r in queries:
        budgets[r['donor_id']] += 1
        if r['family'] == 'GSFM':
            loci[r['donor_id']].add((str(r['chromosome']), int(r['start']), int(r['end'])))
    family = rows[0]['family']
    expected_sites = set(policy['gefm']['sites']) if family == 'GEFM' else {'AFR', 'AMR', 'EAS', 'EUR', 'SAS'}
    if set(sites) != expected_sites:
        issues.append('One or more predeclared sites are absent or substituted')
    expected = policy['gsfm']['query_loci'] if family == 'GSFM' else policy['gefm']['query_probes']
    if set(budgets.values()) != {expected}:
        issues.append('Donor query budgets differ from the frozen final protocol')
    if loci and any(v != next(iter(loci.values())) for v in loci.values()):
        issues.append('GSFM query loci are not shared across all evaluated donors')
    if family == 'GSFM':
        issues.extend(_gsfm_query_issues(queries, policy['gsfm']))
    if family == 'GEFM' and not config.get('verified_donor_crosswalk_sha256'):
        issues.append('GEFM lacks verified canonical donor crosswalk provenance')
    if family == 'GEFM' and any(int(r.get('n_cells', 0)) != policy['gefm']['probe_cells'] for r in queries):
        issues.append('GEFM query probes do not have the frozen single-donor cell count')
    appearances = defaultdict(set)
    for site, people in sites.items():
        for donor in people:
            appearances[donor].add(site)
    if any(len(v) != 1 for v in appearances.values()):
        issues.append('A canonical donor appears in multiple final sites')
    issues = list(dict.fromkeys(issues))
    return {'status': 'blocked' if issues else 'final_input_minima_met_not_a_precision_guarantee',
            'blocking_issues': issues, 'queried_donors_by_role': {r: len(d) for r, d in donors.items()},
            'nonmember_fpr_resolution': 1 / len(donors['holdout']) if donors['holdout'] else None,
            'expected_fp_at_1pct': .01 * len(donors['holdout']),
            'primary_scope': policy['primary_scope'], 'site_specific_1pct_claim': False}
