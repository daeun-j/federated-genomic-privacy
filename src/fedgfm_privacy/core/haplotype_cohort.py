"""Source-first GSFM duplicate-control selection and globally consistent roles.

No target model/attack outcomes are accepted. A strict sensitivity cohort is
selected from content hashes before roles and has no shared sequence between
different retained donors. It is a separate training dataset, not a query
subset of a model trained on the larger shared-input cohort.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from .donor_roles import ROLES, assign_roles, validate_donor_roles

FRACTIONS = {'train': .25, 'holdout': .25, 'validation': .10,
             'shadow_train': .25, 'shadow_holdout': .15}
LABEL_FIELDS = ('split', 'role_name', 'evaluation_scope', 'target_member',
                'shadow_member', 'target_in_training', 'shadow_in_training', 'member')


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_index(catalog):
    """Whitelist source identities/coordinates/hashes; never consume old roles."""
    per_locus, site, per_slot = defaultdict(lambda: defaultdict(set)), {}, {}
    for row in catalog:
        donor, ancestry = str(row['donor_id']), str(row['site'])
        locus = (str(row['chromosome']), int(row['start']), int(row['end']))
        haplotype, content = int(row['haplotype']), str(row['sequence_hash'])
        if haplotype not in (0, 1) or len(content) != 64:
            raise ValueError('Actual source slot needs a haplotype index and SHA256')
        if donor in site and site[donor] != ancestry:
            raise ValueError('Source donor occurs in several ancestry sites')
        key = donor, locus, haplotype
        if key in per_slot:
            raise ValueError('Source catalog repeats a donor/locus/haplotype')
        site[donor], per_slot[key] = ancestry, content
        per_locus[locus][donor].add(content)
    donors = set(site)
    for locus, people in per_locus.items():
        if set(people) != donors or any((d, locus, h) not in per_slot for d in donors for h in (0, 1)):
            raise ValueError('Every candidate locus must cover all donors and both haplotypes')
    if not donors:
        raise ValueError('Source catalog is empty')
    return dict(per_locus), site, per_slot


def independent_cohort(per_locus, site, loci, *, seed=42, minimum_site_donors=10,
                       time_limit=10.):
    """MILP: maximize eligible ancestry sites, then actual donor count.

    Each sequence hash may have at most one selected donor owner. Homozygous
    slots of the same donor remain two biological slots, not two owners.
    A selected ancestry contains enough donors for all five roles. The finite
    candidate pool and time limit are recorded; a time-limited incumbent is a
    feasible cohort, never an optimality claim.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    if minimum_site_donors < 5 or time_limit <= 0:
        raise ValueError('Declare a valid five-role minimum and positive time limit')
    donors, ancestries = sorted(site), sorted(set(site.values()))
    di = {d: i for i, d in enumerate(donors)}
    si = {s: len(donors) + i for i, s in enumerate(ancestries)}
    owners = defaultdict(set)
    for locus in loci:
        for donor in donors:
            for content in per_locus[locus][donor]:
                owners[content].add(donor)
    rr, cc, values, lower, upper = [], [], [], [], []
    for content, people in sorted(owners.items()):
        r = len(lower)
        for donor in sorted(people):
            rr.append(r); cc.append(di[donor]); values.append(1.)
        lower.append(-np.inf); upper.append(1.)
    for ancestry in ancestries:
        people = [d for d in donors if site[d] == ancestry]
        for weight, lo, hi in [(-minimum_site_donors, 0., np.inf),
                               (-len(people), -np.inf, 0.)]:
            r = len(lower)
            for donor in people:
                rr.append(r); cc.append(di[donor]); values.append(1.)
            rr.append(r); cc.append(si[ancestry]); values.append(float(weight))
            lower.append(lo); upper.append(hi)
    dimensions = len(donors) + len(ancestries)
    matrix = coo_matrix((values, (rr, cc)), shape=(len(lower), dimensions)).tocsc()
    # All tie weights together are <1e-4; they cannot replace one donor or site.
    tie = np.array([int(stable([seed, d])[:12], 16) / 16**12 for d in donors])
    site_bonus = len(donors) + 1
    objective = np.concatenate([-np.ones(len(donors)) - tie * 1e-4 / len(donors),
                                -np.full(len(ancestries), site_bonus)])
    result = milp(objective, integrality=np.ones(dimensions), bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(matrix, np.asarray(lower), np.asarray(upper)),
                  options={'time_limit': float(time_limit), 'mip_rel_gap': 0.})
    selected = [] if result.x is None else [d for d in donors if result.x[di[d]] > .5]
    selected_set = set(selected)
    if any(len(people & selected_set) > 1 for people in owners.values()):
        raise ValueError('MILP incumbent violates sequence-owner disjointness')
    counts = dict(sorted(Counter(site[d] for d in selected).items()))
    if any(n < minimum_site_donors for n in counts.values()):
        raise ValueError('MILP incumbent leaves an undersized ancestry stratum')
    return selected, {'status': int(result.status), 'message': result.message,
        'optimal': result.status == 0, 'feasible_incumbent': result.x is not None,
        'loci': [list(l) for l in loci], 'donors': len(selected), 'ancestry_counts': counts,
        'eligible_ancestry_sites': len(counts), 'minimum_site_donors': minimum_site_donors,
        'objective': 'max eligible ancestry sites, then donor count, then seeded identity tie weights',
        'time_limit_seconds': float(time_limit), 'mip_gap': None if result.get('mip_gap') is None else float(result.mip_gap),
        'mip_dual_bound': None if result.get('mip_dual_bound') is None else float(result.mip_dual_bound),
        'selected_donor_ids_sha256': stable(selected), 'selected_donor_ids': selected,
        'seed': seed, 'old_roles_or_target_outcomes_used': False}


def select_strict_pair(catalog, *, block_starts, seed=42, minimum_site_donors=10,
                       time_limit=10., progress=None):
    per_locus, site, slots = source_index(catalog)
    block = lambda locus: max((i for i, start in enumerate(block_starts) if locus[1] >= start), default=-1)
    pairs = [pair for pair in itertools.combinations(sorted(per_locus), 2)
             if block(pair[0]) != block(pair[1]) and min(block(l) for l in pair) >= 0]
    if not pairs:
        raise ValueError('At least two nonoverlapping cross-block common source loci are required')
    reports, best = [], None
    for pair in pairs:
        selected, report = independent_cohort(per_locus, site, pair, seed=seed,
            minimum_site_donors=minimum_site_donors, time_limit=time_limit)
        reports.append(report)
        if progress:
            progress(report)
        if selected:
            key = (-report['eligible_ancestry_sites'], -len(selected), stable([seed, pair]))
            if best is None or key < best[0]:
                best = key, pair, selected, report
    if best is None:
        raise ValueError('No strict cohort supports all five roles with the declared per-site minimum')
    _, pair, selected, chosen = best
    return selected, pair, {'policy': 'source_only_cross_block_two_locus_hash_owner_independent_set_v1',
        'source_donors': len(site), 'source_candidate_loci': len(per_locus), 'candidate_pairs': len(pairs),
        'selected_loci': [list(l) for l in pair], 'selected_donors': len(selected),
        'selected_ancestry_counts': chosen['ancestry_counts'], 'seed': seed,
        'all_pair_solutions_optimal': all(r['optimal'] or r['status'] == 2 for r in reports),
        'scope_of_optimality': 'declared existing clean-locus candidate pairs only; not all genomic regions',
        'old_role_labels_or_target_model_scores_used': False, 'pair_reports': reports,
        'selected_donor_ids_sha256': stable(selected), 'selected_donor_ids': selected}


def global_roles(source_roster, selected, strict_packages, *, seed=42, minimum_per_role=2):
    """Assign strict source-selected donors first; fill original site quotas.

    Original per-site counts are preserved, but individual v3 assignments are
    newly generated. All v3 arms use this one identity/role ledger. Old v2 files
    remain unchanged. The previous individual labels are never selection inputs.
    """
    source_roster = [dict(r) for r in source_roster]
    selected = set(selected)
    lookup = {r['donor_id']: r for r in source_roster}
    if len(lookup) != len(source_roster) or not selected <= set(lookup):
        raise ValueError('Strict selection must be a unique subset of canonical source donors')
    quotas = defaultdict(Counter)
    for row in source_roster:
        quotas[row['site']][row['split']] += 1
    def raw(row, package=None):
        return {k: v for k, v in row.items() if k not in LABEL_FIELDS} | (
            {'package_fingerprint': package} if package is not None else {})
    anchors, anchor_report = [], {}
    for ancestry, counts in sorted(quotas.items()):
        people = [d for d in sorted(selected) if lookup[d]['site'] == ancestry]
        if not people:
            continue
        # Preserve the primary design's label proportions as closely as the
        # five-role minimum permits, rather than enriching rare selected
        # haplotypes in a different membership class by using GE fractions.
        fractions = {role: Fraction(counts[role], sum(counts.values())) for role in ROLES}
        rows, report = assign_roles([raw(lookup[d], strict_packages[d]) for d in people],
            fractions=fractions, seed=seed, minimum_per_role_per_stratum=minimum_per_role)
        anchors.extend(rows); anchor_report[ancestry] = report
    anchor_labels = {r['donor_id']: r for r in anchors}
    assigned = dict(anchor_labels)
    remaining_reports = {}
    for ancestry, counts in sorted(quotas.items()):
        anchored = Counter(r['split'] for r in anchors if r['site'] == ancestry)
        remaining_quotas = {role: counts[role] - anchored[role] for role in ROLES}
        if min(remaining_quotas.values()) < 0:
            raise ValueError('Strict role anchors exceed the preserved site quotas')
        remaining = [raw(r) for r in source_roster if r['site'] == ancestry and r['donor_id'] not in selected]
        if remaining:
            rows, report = assign_roles(remaining, exact_quotas=remaining_quotas, seed=seed,
                minimum_per_role_per_stratum=minimum_per_role)
            assigned.update({r['donor_id']: r for r in rows})
            remaining_reports[ancestry] = report
        elif sum(remaining_quotas.values()):
            raise ValueError('Remaining role quota has no source donors')
    primary = []
    for original in source_roster:
        row = dict(original)
        row.update({field: assigned[row['donor_id']][field] for field in LABEL_FIELDS})
        row['dataset_version'] = 'donor_membership_v3'
        row['strict_sensitivity_selected'] = row['donor_id'] in selected
        primary.append(row)
    validate_donor_roles(primary)
    strict = []
    for row in primary:
        if row['donor_id'] in selected:
            strict.append({**row, 'package_fingerprint': strict_packages[row['donor_id']]})
    validate_donor_roles(strict)
    final = defaultdict(Counter)
    for row in primary:
        final[row['site']][row['split']] += 1
    if dict(final) != dict(quotas):
        raise ValueError('V3 primary roles changed the preserved per-site donor quotas')
    return primary, strict, {'policy': 'strict_source_subset_role_anchors_then_remaining_site_quotas_v1',
        'seed': seed, 'old_individual_roles_reused': False, 'old_per_site_role_counts_preserved': True,
        'same_person_same_role_in_all_v3_arms': True,
        'strict_anchor_report': anchor_report, 'remaining_reports': remaining_reports,
        'global_role_ledger_sha256': stable(sorted((r['donor_id'], r['site'], r['split']) for r in primary))}


def sharing_audit(catalog):
    owners, roles, slots = defaultdict(set), defaultdict(set), []
    for row in catalog:
        owners[row['sequence_hash']].add(row['donor_id'])
        roles[row['sequence_hash']].add(row['split'])
        slots.append(row)
    shared = {h for h, ds in owners.items() if len(ds) > 1}
    crossing = {h for h in shared if len(roles[h]) > 1}
    return {'donors': len({r['donor_id'] for r in slots}), 'window_slots': len(slots),
        'distinct_sequence_contents': len(owners), 'cross_donor_shared_hashes': len(shared),
        'cross_role_shared_hashes': len(crossing),
        'slots_with_cross_donor_shared_content': sum(r['sequence_hash'] in shared for r in slots),
        'slots_with_cross_role_shared_content': sum(r['sequence_hash'] in crossing for r in slots),
        'same_donor_homozygous_slots_are_not_independent_people': True}
