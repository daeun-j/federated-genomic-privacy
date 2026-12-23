"""Fail-closed identity checks; synthetic metadata, not cohort evidence."""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fedgfm_privacy.core.final_assets import identity_map, inventory


def reviewed(**updates):
    return {'dataset_id': 'study', 'source_donor_id': 'source1', 'donor_id': 'person1',
            'verified': True, 'identity_evidence': 'documented author subject link',
            'independence_evidence': 'reviewed study participant crosswalk', **updates}


class IdentityInputTests(unittest.TestCase):
    def test_original_reviewed_schema_and_repeated_aliases_remain_supported(self):
        rows = [reviewed(), reviewed(dataset_id='another-study')]
        self.assertEqual(set(identity_map(rows).values()), {'person1'})

    def test_unreviewed_rows_are_never_promoted(self):
        row = reviewed(verified=False, identity_verified=True,
                       independence_verified=False, training_eligible=False)
        self.assertEqual(identity_map([row]), {})
        row['verified'] = True
        with self.assertRaisesRegex(ValueError, 'independence_verified'):
            identity_map([row])

    def test_optional_review_flags_cannot_contradict_verified(self):
        for field in ('identity_verified', 'independence_verified', 'training_eligible'):
            for false_value in (False, 'false', '0', '', None):
                with self.subTest(field=field, false_value=false_value):
                    with self.assertRaisesRegex(ValueError, field):
                        identity_map([reviewed(**{field: false_value})])
        self.assertTrue(identity_map([reviewed(identity_verified='true',
                                              independence_verified='yes', training_eligible='1')]))

    def test_missing_dataset_source_canonical_and_evidence_are_rejected(self):
        for field in ('dataset_id', 'source_donor_id', 'donor_id',
                      'identity_evidence', 'independence_evidence'):
            for missing in ('', '  ', None, float('nan'), 'unknown', '<NA>'):
                with self.subTest(field=field, missing=missing):
                    with self.assertRaises(ValueError):
                        identity_map([reviewed(**{field: missing})])

    def test_pooled_source_or_canonical_labels_are_rejected(self):
        for field in ('source_donor_id', 'donor_id'):
            for ambiguous in ('person1,person2', 'person1;person2', 'person1|person2',
                              ' pooled ', 'mixed', 'multiple donors'):
                with self.subTest(field=field, ambiguous=ambiguous):
                    with self.assertRaises(ValueError):
                        identity_map([reviewed(**{field: ambiguous})])

    def test_whitespace_does_not_hide_a_conflicting_source_mapping(self):
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            identity_map([reviewed(), reviewed(dataset_id=' study ', source_donor_id=' source1 ',
                                               donor_id='another-person')])

    def test_equivalent_trimmed_rows_are_accepted_without_changing_input(self):
        row = reviewed(dataset_id=' study ', source_donor_id=' source1 ', donor_id=' person1 ')
        snapshot = copy.deepcopy(row)
        self.assertEqual(identity_map([reviewed(), row]), {('study', 'source1'): 'person1'})
        self.assertEqual(row, snapshot)

    def test_inventory_excludes_pooled_and_unknown_source_cells_before_counting(self):
        import pandas as pd
        metadata = pd.DataFrame([{'dataset_id': 'study', 'donor_id': f'source{i}'} for i in range(5)]
                                + [{'dataset_id': 'study', 'donor_id': value}
                                   for value in ('D1,D2', None, float('nan'), 'unknown')])
        class Obs:
            def read(self, value_filter, column_names):
                return iter([SimpleNamespace(to_pandas=lambda: metadata[column_names].copy())])
        datasets = pd.DataFrame({'dataset_id': ['study'], 'collection_id': ['collection']})
        table = SimpleNamespace(read=lambda: SimpleNamespace(concat=lambda:
                                SimpleNamespace(to_pandas=lambda: datasets)))
        class Census(dict):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
        api = SimpleNamespace(get_census_version_description=lambda _: {'release_build': '2000-01-01'},
                              open_soma=lambda **_: Census(census_info={'datasets': table},
                                  census_data={'homo_sapiens': SimpleNamespace(obs=Obs())}))
        profile = {'gefm': {'census_version': 'stable', 'sites': {'site_0': 'lung'}},
                   'role_counts': {'train': 1, 'holdout': 1, 'validation': 1,
                                   'shadow_train': 1, 'shadow_holdout': 1}}
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {'cellxgene_census': api}):
            report = inventory(Path(directory), profile)
        self.assertEqual(report['source_donor_keys_not_independent_people'], 5)
        self.assertEqual(report['excluded_cells_with_unknown_or_pooled_donor_by_site'], {'site_0': 4})
        self.assertFalse(report['expression_downloaded'])


if __name__ == '__main__':
    unittest.main()
