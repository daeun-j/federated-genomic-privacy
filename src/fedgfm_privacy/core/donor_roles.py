"""Membership-blind donor roles, with matched target/shadow training sizes.

Candidate content here means a whole donor package. Individual windows may be
shared by different people; their hashes must not be used as package hashes.
Canonical identities are supplied evidence, not an automatic identity test.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction


ROLES = ('train', 'holdout', 'validation', 'shadow_train', 'shadow_holdout')
ROLE_NAMES = {
    'train': 'target_train', 'holdout': 'target_nonmember',
    'validation': 'validation', 'shadow_train': 'shadow_train',
    'shadow_holdout': 'shadow_nonmember',
}
DEFAULT_FRACTIONS = dict(zip(ROLES, (.25, .25, .10, .25, .15)))
MISSING = {'', 'none', 'nan', 'na', 'n/a', '<na>', 'unknown', 'unassigned',
           'not reported', 'not available', 'not provided', 'unspecified',
           'unknown donor', 'pool', 'pooled', 'mixed'}
POLICY = 'canonical_donor_roles_matched_training_v1'


class InfeasibleDonorSplit(ValueError):
    """A split could not meet the declared counts; ``report`` preserves why."""
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def person_id(value):
    value = str(value).strip() if value is not None else ''
    if (value.lower() in MISSING or any(x in value for x in ',;|')
            or re.match(r'^(pool|pooled|mixed)(?:$|[_:\s-])', value, re.IGNORECASE)):
        raise ValueError('A canonical donor/alias must identify one known person; pooled or missing IDs are invalid')
    return value


def _text(value, description):
    value = str(value).strip() if value is not None else ''
    if not value or value.lower() in MISSING:
        raise ValueError(f'{description} must be nonempty')
    return value


def _alias_rules(aliases):
    names, sources = {}, {}
    for key, value in (aliases or {}).items():
        canonical = person_id(value)
        if isinstance(key, tuple):
            if len(key) != 2:
                raise ValueError('Source aliases use (dataset_id, source_donor_id) keys')
            sources[(_text(key[0], 'dataset_id'), person_id(key[1]))] = canonical
        else:
            names[person_id(key)] = canonical
    return names, sources


def _resolve(value, aliases):
    value, seen = person_id(value), set()
    while value in aliases and aliases[value] != value:
        if value in seen:
            raise ValueError('Canonical donor alias rules contain a cycle')
        seen.add(value)
        value = aliases[value]
    return value


def prepare_roster(rows, *, aliases=None, require_package_fingerprint=True):
    """Normalize identities and quarantine all owners of duplicate donor packages.

    An alias rule may use a globally qualified ID or a (dataset, source ID) key.
    Literal source-ID equality across different datasets is never a merge rule.
    Returned rows preserve metadata but contain canonical ``donor_id`` values.
    """
    rows = [dict(r) for r in rows]
    names, source_rules = _alias_rules(aliases)
    # Explicit donor_aliases are claims made by the caller, never guessed here.
    for row in rows:
        canonical = _resolve(row.get('donor_id'), names)
        row_aliases = row.get('donor_aliases', [])
        if not isinstance(row_aliases, (list, tuple, set)):
            raise ValueError('donor_aliases must be an explicit collection, not a delimited string')
        for alias in row_aliases:
            alias = person_id(alias)
            if alias in names and _resolve(names[alias], names) != canonical:
                raise ValueError('Conflicting explicit donor aliases')
            names[alias] = canonical
    normalized, source_owners = [], {}
    for original in rows:
        row = dict(original)
        canonical = _resolve(row.get('donor_id'), names)
        source = None
        if row.get('source_donor_id') is not None:
            source = (_text(row.get('dataset_id'), 'dataset_id'), person_id(row['source_donor_id']))
            if source in source_rules:
                canonical = _resolve(source_rules[source], names)
            owner = source_owners.setdefault(source, canonical)
            if owner != canonical:
                raise ValueError('One dataset/source donor maps to conflicting canonical people')
        if row.get('canonical_donor_id') is not None:
            if _resolve(row['canonical_donor_id'], names) != canonical:
                raise ValueError('Conflicting canonical_donor_id and donor/source alias mapping')
        row['donor_id'] = canonical
        row['site'] = _text(row.get('site'), 'site')
        row['stratum_id'] = _text(row.get('stratum_id', row['site']), 'stratum_id')
        digest = row.get('package_fingerprint')
        if digest is not None:
            digest = str(digest).strip().lower()
            if not re.fullmatch('[0-9a-f]{64}', digest):
                raise ValueError('package_fingerprint must be a full SHA256 of the whole donor package')
            row['package_fingerprint'] = digest
        elif require_package_fingerprint:
            raise ValueError('Each donor package needs a package_fingerprint before assigning roles')
        normalized.append(row)
    owners = defaultdict(set)
    for row in normalized:
        if row.get('package_fingerprint'):
            owners[row['package_fingerprint']].add(row['donor_id'])
    duplicate_hashes = {digest for digest, people in owners.items() if len(people) > 1}
    excluded = {donor for digest in duplicate_hashes for donor in owners[digest]}
    kept = [row for row in normalized if row['donor_id'] not in excluded]
    report = {
        'input_rows': len(rows), 'input_canonical_donors': len({r['donor_id'] for r in normalized}),
        'retained_rows': len(kept), 'retained_canonical_donors': len({r['donor_id'] for r in kept}),
        'identical_cross_donor_package_groups': len(duplicate_hashes),
        'quarantined_donors': [{'donor_id': donor, 'reason': 'cross_donor_identical_package'}
                               for donor in sorted(excluded)],
        'identity_scope': 'supplied_canonical_subject_ids_and_explicit_aliases_not_genetic_identity_verification',
        'deduplication_unit': 'whole_donor_package', 'selection_uses_membership_labels': False,
        'shared_individual_window_hashes_are_allowed': True,
        'package_fingerprints_complete': all(r.get('package_fingerprint') for r in kept),
    }
    return kept, report


def _bounded_hamilton(total, weights, lower, upper):
    """Bounded proportional quotas followed by exact largest-remainder rounding."""
    keys = sorted(weights, key=str)
    if (not isinstance(total, int) or any(lower[k] < 0 or upper[k] < lower[k] for k in keys)
            or total < sum(lower.values()) or total > sum(upper.values())):
        raise ValueError('Requested donor count is outside the bounded allocation capacity')
    weights = {k: Fraction(str(weights[k])) for k in keys}
    if any(w <= 0 for w in weights.values()):
        raise ValueError('Allocation weights must be positive')
    def at(scale):
        return {k: min(Fraction(upper[k]), max(Fraction(lower[k]), scale * weights[k])) for k in keys}
    points = sorted({Fraction(0)} | {Fraction(lower[k]) / weights[k] for k in keys}
                    | {Fraction(upper[k]) / weights[k] for k in keys})
    previous, previous_total, ideals = Fraction(0), sum(lower.values()), None
    for point in points:
        values = at(point)
        value_total = sum(values.values())
        if value_total == total:
            ideals = values
            break
        if previous_total < total < value_total:
            midpoint = (previous + point) / 2
            slope = sum(weights[k] for k in keys if lower[k] < midpoint * weights[k] < upper[k])
            ideals = at(previous + Fraction(total - previous_total) / slope)
            break
        previous, previous_total = point, value_total
    if ideals is None:
        raise ValueError('Bounded donor apportionment has no feasible solution')
    counts = {k: int(ideals[k] // 1) for k in keys}
    extra = total - sum(counts.values())
    order = sorted(keys, key=lambda k: (-(ideals[k] - counts[k]), str(k)))
    for key in order:
        if extra and counts[key] < upper[key]:
            counts[key] += 1
            extra -= 1
    if extra or sum(counts.values()) != total:
        raise ValueError('Donor apportionment failed exact rounding')
    return counts


def proportional_role_counts(n, *, fractions=None, minimum=2):
    """Use every actual donor, with exactly matched train/shadow-train sizes."""
    if not isinstance(n, int) or not isinstance(minimum, int) or minimum < 1 or n < 5 * minimum:
        raise ValueError('Too few actual donors for five roles at the declared per-role minimum')
    fractions = {k: Fraction(str(v)) for k, v in (fractions or DEFAULT_FRACTIONS).items()}
    if (set(fractions) != set(ROLES) or any(v <= 0 for v in fractions.values())
            or sum(fractions.values()) != 1 or fractions['train'] != fractions['shadow_train']):
        raise ValueError('Five positive fractions must sum to one and match target/shadow training')
    others = ('holdout', 'validation', 'shadow_holdout')
    best = None
    for train in range(minimum, (n - 3 * minimum) // 2 + 1):
        allocation = _bounded_hamilton(n - 2 * train, {k: fractions[k] for k in others},
            {k: minimum for k in others}, {k: n - 2 * train - 2 * minimum for k in others})
        counts = {**allocation, 'train': train, 'shadow_train': train}
        error = sum((Fraction(counts[k]) - n * fractions[k]) ** 2 for k in ROLES)
        key = error, abs(Fraction(train) - n * fractions['train']), train
        if best is None or key < best[0]:
            best = key, counts
    return {role: best[1][role] for role in ROLES}


def _people_and_groups(rows):
    memberships = defaultdict(set)
    for row in rows:
        memberships[row['donor_id']].add((row['site'], row['stratum_id']))
    groups = defaultdict(list)
    for donor, signature in memberships.items():
        groups[tuple(sorted(signature))].append(donor)
    return memberships, groups


def _exact_group_counts(groups, quotas, minimum):
    if (set(quotas) != set(ROLES) or any(not isinstance(v, int) or v < 1 for v in quotas.values())
            or quotas['train'] != quotas['shadow_train']):
        raise ValueError('Exact quotas require five positive integer counts and matched training counts')
    sizes = {group: len(people) for group, people in groups.items()}
    if sum(quotas.values()) != sum(sizes.values()):
        raise ValueError('Exact donor quotas must equal the retained canonical roster; no silent donor omission')
    lower = {g: minimum for g in groups}
    training = _bounded_hamilton(quotas['train'], sizes, lower,
                                 {g: (sizes[g] - 3 * minimum) // 2 for g in groups})
    counts = {g: {'train': training[g], 'shadow_train': training[g]} for g in groups}
    remaining = {g: sizes[g] - 2 * training[g] for g in groups}
    for role, reserved_roles in [('holdout', 2), ('validation', 1), ('shadow_holdout', 0)]:
        allocated = _bounded_hamilton(quotas[role], sizes, lower,
                                      {g: remaining[g] - reserved_roles * minimum for g in groups})
        for group in groups:
            counts[group][role] = allocated[group]
            remaining[group] -= allocated[group]
    if any(remaining.values()):
        raise ValueError('Exact role allocation omitted donors')
    return counts


def _labels(role):
    scope = 'target' if role in {'train', 'holdout'} else 'shadow' if role in {'shadow_train', 'shadow_holdout'} else None
    return {'split': role, 'role_name': ROLE_NAMES[role], 'evaluation_scope': scope,
            'target_in_training': role == 'train', 'shadow_in_training': role == 'shadow_train',
            'target_member': int(role == 'train') if scope == 'target' else None,
            'shadow_member': int(role == 'shadow_train') if scope == 'shadow' else None,
            'member': int(role in {'train', 'shadow_train'}) if scope is not None else None}


def validate_donor_roles(rows, *, aliases=None):
    """Check canonical/alias roles and donor-package uniqueness, not window uniqueness."""
    normalized, audit = prepare_roster(rows, aliases=aliases)
    if audit['quarantined_donors']:
        raise ValueError('Identical donor packages must be resolved before role assignment')
    roles = defaultdict(set)
    for row in normalized:
        role = row.get('split')
        if role not in ROLES:
            raise ValueError('Unknown donor role')
        roles[row['donor_id']].add(role)
        for field, expected in _labels(role).items():
            if field in row and row[field] != expected:
                raise ValueError(f'Role-dependent membership label disagrees: {field}')
    if any(len(v) != 1 for v in roles.values()):
        raise ValueError('A canonical donor/alias crosses membership roles')
    return True


def assign_roles(roster, *, exact_quotas=None, fractions=None, seed=42,
                 minimum_per_role_per_stratum=2, aliases=None):
    """Return ``(assigned_rows, report)`` using the observed canonical roster.

    Multi-site donors are assigned once, in groups defined by their complete
    site/technical-stratum signature. Such groups are never split by tissue.
    Small signatures fail explicitly rather than inventing donors or weakening
    the declared minimum. ``InfeasibleDonorSplit.report`` retains that audit.
    """
    if not isinstance(minimum_per_role_per_stratum, int) or minimum_per_role_per_stratum < 1:
        raise ValueError('A positive integer per-role donor minimum is required')
    if not isinstance(seed, int):
        raise ValueError('Freeze an integer donor-split seed')
    if exact_quotas is not None and fractions is not None:
        raise ValueError('Choose exact quotas or proportional fractions')
    roster = list(roster)
    if any(any(k in row for k in ('split', 'member', 'target_member', 'shadow_member')) for row in roster):
        raise ValueError('Assign roles from a pre-membership donor roster, not old membership labels')
    rows, roster_audit = prepare_roster(roster, aliases=aliases)
    memberships, groups = _people_and_groups(rows)
    report = {'policy': POLICY, 'seed': seed, 'minimum_per_role_per_stratum': minimum_per_role_per_stratum,
        'roster_audit': roster_audit, 'membership_label_status': 'planned_from_frozen_role_not_verified_against_training_exposure',
        'training_exposure_verification_required': True, 'selection_uses_target_labels_or_scores': False,
        'low_fpr_precision_guaranteed': False, 'training_ready': False}
    small = [{'memberships': [list(m) for m in group], 'actual_donors': len(donors),
              'required_for_five_roles': 5 * minimum_per_role_per_stratum}
             for group, donors in sorted(groups.items()) if len(donors) < 5 * minimum_per_role_per_stratum]
    if not groups or small:
        report.update(status='blocked_small_actual_donor_stratum', infeasible_strata=small)
        raise InfeasibleDonorSplit('Actual donor strata cannot satisfy the declared five-role split', report)
    try:
        counts = (_exact_group_counts(groups, exact_quotas, minimum_per_role_per_stratum)
                  if exact_quotas is not None else
                  {g: proportional_role_counts(len(d), fractions=fractions, minimum=minimum_per_role_per_stratum)
                   for g, d in groups.items()})
    except ValueError as error:
        report.update(status='blocked_actual_donor_quotas', blocking_issue=str(error))
        raise InfeasibleDonorSplit(str(error), report) from error
    assignment = {}
    group_reports = []
    for group, donors in sorted(groups.items()):
        donors = sorted(donors, key=lambda d: stable_hash([seed, 'donor-role', d]))
        offset = 0
        for role in ROLES:
            for donor in donors[offset:offset + counts[group][role]]:
                assignment[donor] = role
            offset += counts[group][role]
        if offset != len(donors):
            raise ValueError('Role allocation does not exhaust the actual stratum')
        group_reports.append({'memberships': [list(m) for m in group], 'actual_donors': len(donors),
                              'counts': {k: counts[group][k] for k in ROLES}})
    assigned = [{**r, **_labels(assignment[r['donor_id']])} for r in rows]
    validate_donor_roles(assigned)
    site_counts = defaultdict(lambda: defaultdict(set))
    for donor, member_sites in memberships.items():
        for site, _ in member_sites:
            site_counts[site][assignment[donor]].add(donor)
    site_report = []
    for site in sorted(site_counts):
        actual = {role: len(site_counts[site][role]) for role in ROLES}
        if actual['train'] != actual['shadow_train']:
            raise ValueError('A site has unmatched target/shadow training donor counts')
        nonmembers = actual['holdout']
        site_report.append({'site': site, 'counts': actual, 'unique_donors': sum(actual.values()),
            'fpr_resolution': 1 / nonmembers, 'expected_fp_at_nominal_1pct': .01 * nonmembers,
            'one_percent_tail_has_fewer_than_one_expected_fp': nonmembers < 100,
            'low_fpr_reporting': 'secondary_exploratory_endpoint_with_donor_CI_required',
            'precision_guaranteed': False})
    person_rows = [{'donor_id': d, 'split': assignment[d], 'memberships': [list(m) for m in sorted(memberships[d])]}
                   for d in sorted(assignment)]
    report.update(status='donor_roles_assigned_native_inputs_and_actual_exposures_not_yet_verified',
        canonical_donors_by_role={role: sum(v == role for v in assignment.values()) for role in ROLES},
        canonical_donors=len(assignment), sites=site_report, strata=group_reports,
        role_assignment_sha256=stable_hash(person_rows),
        same_canonical_donor_crosses_roles=False, matched_target_shadow_training_within_sites=True,
        role_names=ROLE_NAMES, compatibility_member_requires_evaluation_scope=True)
    return assigned, report
