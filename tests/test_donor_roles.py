"""Role allocation regressions; synthetic people do not constitute research data."""
from __future__ import annotations

import hashlib
import unittest
from collections import Counter

from fedgfm_privacy.core.donor_roles import (
    InfeasibleDonorSplit, ROLES, assign_roles, person_id, prepare_roster,
    proportional_role_counts, validate_donor_roles,
)


def row(donor, site='site_0', **extra):
    return {'donor_id': donor, 'site': site,
            'package_fingerprint': hashlib.sha256(donor.encode()).hexdigest(), **extra}


def roster(sizes):
    return [row(f'{site}:d{i}', site) for site, n in sizes.items() for i in range(n)]


class DonorRoleTests(unittest.TestCase):
    def test_current_gsfm_exact_quotas_use_all_actual_people_and_match_each_site(self):
        actual = roster({'AFR': 660, 'AMR': 347, 'EAS': 504, 'EUR': 503, 'SAS': 489})
        quotas = dict(zip(ROLES, [400, 1000, 200, 400, 503]))
        assigned, report = assign_roles(actual, exact_quotas=quotas)
        self.assertEqual(report['canonical_donors_by_role'], quotas)
        self.assertEqual(report['canonical_donors'], 2503)
        self.assertEqual(len(assigned), 2503)
        for site in report['sites']:
            self.assertEqual(site['counts']['train'], site['counts']['shadow_train'])
            self.assertTrue(all(n >= 2 for n in site['counts'].values()))
        self.assertTrue(validate_donor_roles(assigned))

    def test_proportional_counts_preserve_every_person_odd_and_even(self):
        for n in range(10, 102):
            with self.subTest(n=n):
                counts = proportional_role_counts(n)
                self.assertEqual(sum(counts.values()), n)
                self.assertEqual(counts['train'], counts['shadow_train'])
                self.assertTrue(all(x >= 2 for x in counts.values()))
        self.assertEqual(proportional_role_counts(20), dict(zip(ROLES, [5, 5, 2, 5, 3])))

    def test_assignment_is_invariant_to_input_order_and_can_be_frozen(self):
        actual = roster({'lung': 21, 'brain': 35})
        first, a = assign_roles(actual, seed=42)
        second, b = assign_roles(list(reversed(actual)), seed=42)
        mapping = lambda rows: {r['donor_id']: r['split'] for r in rows}
        self.assertEqual(mapping(first), mapping(second))
        self.assertEqual(a['role_assignment_sha256'], b['role_assignment_sha256'])
        changed, _ = assign_roles(actual, seed=123)
        self.assertNotEqual(mapping(first), mapping(changed))

    def test_known_aliases_and_other_tissue_rows_keep_one_role(self):
        actual = []
        aliases = {}
        for i in range(20):
            person = f'person{i}'
            aliases[f'other_name{i}'] = person
            actual.extend([row(person, 'lung'), row(f'other_name{i}', 'liver',
                package_fingerprint=hashlib.sha256(f'other_tissue:{person}'.encode()).hexdigest())])
        assigned, report = assign_roles(actual, aliases=aliases)
        self.assertEqual(report['canonical_donors'], 20)
        self.assertEqual(len(assigned), 40)
        by_person = {}
        for r in assigned:
            by_person.setdefault(r['donor_id'], set()).add(r['split'])
        self.assertTrue(all(len(v) == 1 for v in by_person.values()))
        self.assertEqual([s['counts'] for s in report['sites']][0], [s['counts'] for s in report['sites']][1])

    def test_source_alias_key_uses_dataset_not_literal_raw_id(self):
        actual = [row('p1', dataset_id='A', source_donor_id='donor1'),
                  row('p2', dataset_id='B', source_donor_id='donor1')]
        kept, report = prepare_roster(actual)
        self.assertEqual(report['retained_canonical_donors'], 2)
        self.assertEqual({r['donor_id'] for r in kept}, {'p1', 'p2'})
        with self.assertRaisesRegex(ValueError, 'conflicting canonical'):
            prepare_roster([actual[0], row('p2', dataset_id='A', source_donor_id='donor1')])

    def test_explicit_dataset_source_alias_merges_roles_before_validation(self):
        first = row('unlinked1', dataset_id='A', source_donor_id='x', split='train')
        second = row('unlinked2', dataset_id='B', source_donor_id='y', split='holdout')
        aliases = {('A', 'x'): 'person', ('B', 'y'): 'person'}
        with self.assertRaisesRegex(ValueError, 'crosses membership roles'):
            validate_donor_roles([first, second], aliases=aliases)

    def test_duplicate_packages_quarantine_all_people_before_any_role(self):
        actual = roster({'lung': 12})
        actual[0]['package_fingerprint'] = actual[1]['package_fingerprint']
        assigned, report = assign_roles(actual)
        self.assertEqual(report['roster_audit']['identical_cross_donor_package_groups'], 1)
        self.assertEqual(len(report['roster_audit']['quarantined_donors']), 2)
        self.assertEqual(report['canonical_donors'], 10)
        self.assertEqual(set(Counter(r['split'] for r in assigned).values()), {2})

    def test_individual_shared_windows_do_not_remove_distinct_people(self):
        actual = roster({'lung': 20})
        for r in actual:
            r['sequence_hash'] = 'same_shared_window'
        assigned, report = assign_roles(actual)
        self.assertEqual(len(assigned), 20)
        self.assertTrue(report['roster_audit']['shared_individual_window_hashes_are_allowed'])

    def test_too_small_actual_stratum_is_not_repaired_with_invented_people(self):
        with self.assertRaises(InfeasibleDonorSplit) as raised:
            assign_roles(roster({'lung': 9, 'liver': 20}))
        report = raised.exception.report
        self.assertEqual(report['status'], 'blocked_small_actual_donor_stratum')
        self.assertEqual(report['infeasible_strata'][0]['actual_donors'], 9)
        self.assertEqual(report['infeasible_strata'][0]['required_for_five_roles'], 10)

    def test_exact_quota_mismatch_and_unmatched_training_fail(self):
        actual = roster({'lung': 20})
        with self.assertRaises(InfeasibleDonorSplit):
            assign_roles(actual, exact_quotas=dict(zip(ROLES, [4, 4, 4, 4, 3])))
        with self.assertRaises(InfeasibleDonorSplit):
            assign_roles(actual, exact_quotas=dict(zip(ROLES, [4, 4, 4, 5, 3])))

    def test_planned_labels_cannot_confuse_shadow_with_target_membership(self):
        assigned, report = assign_roles(roster({'lung': 20}))
        for r in assigned:
            self.assertEqual(r['target_in_training'], r['split'] == 'train')
            if r['split'] == 'shadow_train':
                self.assertIsNone(r['target_member'])
                self.assertEqual(r['shadow_member'], 1)
                self.assertEqual(r['evaluation_scope'], 'shadow')
            if r['split'] == 'validation':
                self.assertIsNone(r['member'])
                self.assertIsNone(r['evaluation_scope'])
        self.assertTrue(report['training_exposure_verification_required'])
        self.assertIn('planned', report['membership_label_status'])

    def test_fpr_resolution_reports_sparse_tail_without_a_precision_guarantee(self):
        _, report = assign_roles(roster({'lung': 20}))
        site = report['sites'][0]
        self.assertEqual(site['fpr_resolution'], 1 / site['counts']['holdout'])
        self.assertTrue(site['one_percent_tail_has_fewer_than_one_expected_fp'])
        self.assertFalse(site['precision_guaranteed'])

    def test_canonical_role_or_label_tampering_is_rejected(self):
        actual, _ = assign_roles(roster({'lung': 20}))
        changed = [dict(r) for r in actual]
        changed[0]['target_member'] = 99
        with self.assertRaisesRegex(ValueError, 'membership label disagrees'):
            validate_donor_roles(changed)
        duplicate = dict(actual[0], split='holdout' if actual[0]['split'] != 'holdout' else 'train')
        for name in ('role_name', 'evaluation_scope', 'target_in_training', 'shadow_in_training',
                     'target_member', 'shadow_member', 'member'):
            duplicate.pop(name)
        with self.assertRaisesRegex(ValueError, 'crosses membership roles'):
            validate_donor_roles(actual + [duplicate])

    def test_mixed_missing_conflicting_and_cyclic_aliases_fail(self):
        for value in [None, 'unknown', 'pool_12', 'd1,d2', 'd1|d2', 'nan']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                person_id(value)
        with self.assertRaisesRegex(ValueError, 'cycle'):
            prepare_roster([row('a')], aliases={'a': 'b', 'b': 'a'})
        with self.assertRaisesRegex(ValueError, 'Conflicting explicit'):
            prepare_roster([row('a', donor_aliases=['x']), row('b', donor_aliases=['x'])])
        with self.assertRaisesRegex(ValueError, 'explicit collection'):
            prepare_roster([row('a', donor_aliases='alias1,alias2')])

    def test_old_membership_labels_do_not_enter_new_role_assignment(self):
        actual = roster({'lung': 20})
        actual[0]['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'pre-membership'):
            assign_roles(actual)


if __name__ == '__main__':
    unittest.main()
