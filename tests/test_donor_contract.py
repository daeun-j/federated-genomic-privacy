"""Real-content integrity and donor-membership contract regressions."""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fedgfm_privacy.core.donor_roles import assign_roles
from fedgfm_privacy.core.donor_contract import (
    aggregate_scores, donor_profile_package_hash, probe_profile_hash,
    raw_cell_profile_hash, validate_units, verify_exposures,
)


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def protocol(family='GSFM'):
    return {'family': family, 'gsfm': {'loci': 10, 'haplotypes_per_locus': 2, 'window_size': 8,
            'blocks': 3, 'block_starts': [0, 100, 200], 'aggregation': 'mean_haplotype_then_mean_locus'},
            'gefm': {'probes_per_donor': 4, 'cells_per_probe': 16, 'cells_per_donor': 64,
                     'aggregation': 'mean_four_probe_scores',
                     'primary_condition': 'one_exact_assay_and_cell_type_per_tissue'}}


def labels(row):
    return {k: row[k] for k in ('split', 'member', 'evaluation_scope', 'target_member',
                               'shadow_member', 'target_in_training')}


def gsfm_fixture():
    loci = [('1', x, x + 8) for x in [0, 10, 20, 30, 100, 110, 120, 200, 210, 220]]
    sequences = ['AAAAAAAA', 'CAAAAAAA', 'GAAAAAAA', 'TAAAAAAA', 'ACAAAAAA']
    roster = []
    for d in range(5):
        parts = []
        for index, (chrom, start, end) in enumerate(loci):
            sequence = sequences[d] if index == 0 else 'AAAAAAAA'
            digest = hashlib.sha256(sequence.encode()).hexdigest()
            parts.append([chrom, start, end, [digest, digest]])
        roster.append({'donor_id': f'd{d}', 'site': 'AFR',
                       'package_fingerprint': stable({'assembly': 'GRCh38', 'loci': parts})})
    roster, _ = assign_roles(roster, minimum_per_role_per_stratum=1)
    units = []
    for person in roster:
        d = int(person['donor_id'][1:])
        for index, (chrom, start, end) in enumerate(loci):
            sequence = sequences[d] if index == 0 else 'AAAAAAAA'
            for hap in (0, 1):
                units.append({**person, 'family': 'GSFM', 'candidate_id': f'd{d}:l{index}:h{hap}',
                    'chromosome': chrom, 'start': start, 'end': end, 'haplotype': hap,
                    'locus_id': f'{chrom}:{start}-{end}', 'assembly': 'GRCh38',
                    'sequence': sequence, 'reference_sequence': 'AAAAAAAA', 'n_cells': 0,
                    'sequence_hash': hashlib.sha256(sequence.encode()).hexdigest()})
    return units, roster, protocol()


def gefm_fixture(directory):
    import anndata
    import pandas as pd
    from scipy import sparse
    genes = np.asarray(['g3', 'g1', 'g2', 'g4'])
    counts = np.zeros((5 * 64, 4), dtype=np.float32)
    counts[:, 0] = np.arange(1, 5 * 64 + 1)
    counts[:, 2] = 2
    data = anndata.AnnData(sparse.csr_matrix(counts),
        obs=pd.DataFrame({'canonical_subject_code': [f'd{i//64}' for i in range(320)],
                          'soma_joinid': np.arange(320), 'assay': ['a1']*320, 'cell_type': ['type1']*320},
                         index=[f'cell{i}' for i in range(320)]),
        var=pd.DataFrame({'feature_id': genes}, index=genes))
    path = Path(directory) / 'raw.h5ad'
    data.write_h5ad(path)
    order = np.argsort(genes)
    axis = hashlib.sha256('\n'.join(genes[order]).encode()).hexdigest()
    matrix = data.X[:, order].tocsr()
    matrix.sort_indices()
    digests = []
    for i in range(320):
        a, b = matrix.indptr[i:i+2]
        digests.append(raw_cell_profile_hash(axis, matrix.indices[a:b], matrix.data[a:b]))
    roster = [{'donor_id': f'd{d}', 'site': 'lung',
               'package_fingerprint': donor_profile_package_hash(digests[d*64:(d+1)*64])} for d in range(5)]
    roster, _ = assign_roles(roster, minimum_per_role_per_stratum=1)
    units = []
    for person in roster:
        d = int(person['donor_id'][1:])
        for probe in range(4):
            ids = list(range(d*64+probe*16, d*64+(probe+1)*16))
            hashes = [digests[i] for i in ids]
            units.append({**person, 'family': 'GEFM', 'candidate_id': f'd{d}:p{probe}',
                          'probe_index': probe, 'n_cells': 16, 'h5ad_path': str(path),
                          'cell_indices': ids, 'cell_ids': [f'cell{i}' for i in ids],
                          'cell_profile_hashes': hashes, 'profile_hash': probe_profile_hash(hashes)})
    return units, roster, protocol('GEFM'), data, path


def score_rows(units, scope='target'):
    result = []
    for unit in units:
        if unit['evaluation_scope'] == scope:
            result.append({'candidate_id': unit['candidate_id'], 'score': len(result) % 20,
                           'run_id': 'r1', 'round': 1, 'attack': 'RA'})
    return result


def actual_ledger(units, scope='target', presentations=2):
    role = 'train' if scope == 'target' else 'shadow_train'
    return [{'candidate_id': r['candidate_id'], 'training_exposures': presentations if r['split'] == role else 0}
            for r in units]


class DonorContractTests(unittest.TestCase):
    def test_actual_gsfm_dna_budget_homozygotes_and_shared_windows_are_valid(self):
        units, roster, spec = gsfm_fixture()
        result = validate_units(iter(units), roster, spec)
        self.assertEqual(result['units'], 100)
        self.assertEqual(result['donors'], 5)
        self.assertTrue(result['shared_windows']['cross_role_partial_window_sharing_allowed'])
        self.assertGreater(result['shared_windows']['window_slots_with_cross_role_shared_content'], 0)
        self.assertEqual(result['shared_windows']['donor_locus_homozygous_pairs'], 50)
        self.assertIsNone(result['actual_training_exposures'])
        self.assertFalse(result['training_exposure_verified'])

    def test_metadata_only_claims_cannot_replace_actual_dna(self):
        units, roster, spec = gsfm_fixture()
        units[0].pop('sequence')
        with self.assertRaisesRegex(ValueError, 'Actual DNA'):
            validate_units(units, roster, spec)

    def test_tampered_dna_or_package_hash_is_rejected(self):
        for change in ('DNA', 'package'):
            units, roster, spec = gsfm_fixture()
            if change == 'DNA':
                units[0]['sequence'] = 'TTTTTTTT'
                error = 'Actual DNA'
            else:
                units[0]['package_fingerprint'] = 'f'*64
                error = 'fingerprints differ'
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                validate_units(units, roster, spec)

    def test_incomplete_or_duplicate_query_budgets_fail(self):
        units, roster, spec = gsfm_fixture()
        with self.assertRaisesRegex(ValueError, 'fixed loci'):
            validate_units(units[1:], roster, spec)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_units(units + [units[0]], roster, spec)

    def test_different_loci_and_overlapping_windows_fail(self):
        units, roster, spec = gsfm_fixture()
        for unit in units:
            if unit['donor_id'] == 'd0' and unit['start'] == 220:
                unit.update(start=230, end=238, locus_id='1:230-238')
        with self.assertRaisesRegex(ValueError, 'same query loci|fingerprint'):
            validate_units(units, roster, spec)
        units, roster, spec = gsfm_fixture()
        for unit in units:
            if unit['start'] == 10:
                unit.update(start=4, end=12, locus_id='1:4-12')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_units(units, roster, spec)

    def test_role_labels_and_full_package_cross_role_identity_fail(self):
        units, roster, spec = gsfm_fixture()
        units[0]['target_member'] = 99
        with self.assertRaisesRegex(ValueError, 'membership labels'):
            validate_units(units, roster, spec)
        units, roster, spec = gsfm_fixture()
        roster[1]['package_fingerprint'] = roster[0]['package_fingerprint']
        with self.assertRaisesRegex(ValueError, 'Identical donor packages'):
            validate_units(units, roster, spec)

    def test_fixed_haplotype_then_locus_mean_is_one_donor_score(self):
        units, _, spec = gsfm_fixture()
        scores = score_rows(units)
        results = aggregate_scores(scores, units, spec)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r['score'] == 9.5 and r['query_units'] == 20 for r in results))
        for row in results:
            self.assertEqual(row['evaluation_scope'], 'target')
            self.assertIn(row['split'], ('train', 'holdout'))

    def test_missing_entire_donor_or_one_query_score_is_not_averaged_away(self):
        units, _, spec = gsfm_fixture()
        scores = score_rows(units)
        for kept in (scores[1:], scores[:20]):
            with self.subTest(n=len(kept)), self.assertRaisesRegex(ValueError, 'Missing query'):
                aggregate_scores(kept, units, spec)

    def test_duplicate_unknown_or_validation_scores_fail(self):
        units, _, spec = gsfm_fixture()
        scores = score_rows(units)
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            aggregate_scores(scores + [scores[0]], units, spec)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            aggregate_scores(scores + [dict(scores[0], candidate_id='unknown')], units, spec)
        val = next(r for r in units if r['split'] == 'validation')
        with self.assertRaisesRegex(ValueError, 'another FL scope'):
            aggregate_scores(scores + [dict(scores[0], candidate_id=val['candidate_id'])], units, spec)

    def test_max_aggregation_score_flips_and_target_label_tampering_fail(self):
        units, _, spec = gsfm_fixture()
        scores = score_rows(units)
        spec['gsfm']['aggregation'] = 'max'
        with self.assertRaisesRegex(ValueError, 'freeze'):
            aggregate_scores(scores, units, spec)
        spec = protocol()
        scores[0]['score_direction'] = 'lower_is_member'
        with self.assertRaisesRegex(ValueError, 'orientation'):
            aggregate_scores(scores, units, spec)
        scores[0].pop('score_direction')
        scores[0]['target_member'] = 99
        with self.assertRaisesRegex(ValueError, 'binary'):
            aggregate_scores(scores, units, spec)

    def test_csv_score_labels_remain_valid_but_nonfinite_scores_fail(self):
        units, _, spec = gsfm_fixture()
        scores = score_rows(units)
        index = {r['candidate_id']: r for r in units}
        for score in scores:
            score['member'] = str(index[score['candidate_id']]['member'])
            score['target_in_training'] = str(index[score['candidate_id']]['target_in_training'])
        self.assertEqual(len(aggregate_scores(scores, units, spec)), 2)
        scores[0]['score'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            aggregate_scores(scores, units, spec)

    def test_missing_run_metadata_is_not_silently_pooled(self):
        units, _, spec = gsfm_fixture()
        scores = score_rows(units)
        scores[0].pop('run_id')
        with self.assertRaisesRegex(ValueError, 'metadata'):
            aggregate_scores(scores, units, spec)

    def test_controls_observations_and_composition_conditions_are_separate(self):
        units, _, spec = gsfm_fixture()
        base = score_rows(units)
        scores = []
        for condition, control, observation, offset in [
                ('primary', 'original', 'global_model', 0),
                ('primary', 'reference', 'global_model', 100),
                ('mixed', 'original', 'global_model', 200),
                ('primary', 'original', 'site_client_upload', 300)]:
            scores.extend({**r, 'data_condition': condition, 'control': control,
                           'observation': observation, 'protocol_fingerprint': 'frozen-v2',
                           'score': r['score'] + offset} for r in base)
        results = aggregate_scores(scores, units, spec)
        self.assertEqual(len(results), 8)
        self.assertEqual({r['score'] for r in results}, {9.5, 109.5, 209.5, 309.5})
        spec['score_group_fields'] = ['run_id', 'round', 'attack']
        with self.assertRaisesRegex(ValueError, 'grouping cannot omit'):
            aggregate_scores(scores, units, spec)

    def test_none_exposures_are_not_run_and_not_actual_zero(self):
        units, _, _ = gsfm_fixture()
        result = verify_exposures(None, units)
        self.assertEqual(result['status'], 'not_run')
        self.assertIsNone(result['actual_training_exposures'])
        self.assertTrue(all(r['training_exposures'] is None for r in result['donors']))
        with self.assertRaisesRegex(ValueError, 'empty'):
            verify_exposures([], units)

    def test_actual_donor_membership_needs_at_least_one_used_datum(self):
        units, _, _ = gsfm_fixture()
        ledger = actual_ledger(units, presentations=0)
        with self.assertRaisesRegex(ValueError, 'no actual training use'):
            verify_exposures(ledger, units)
        active = next(i for i, row in enumerate(units) if row['split'] == 'train')
        ledger[active]['training_exposures'] = 1
        result = verify_exposures(ledger, units)
        self.assertEqual(result['actual_training_exposures'], 1)
        member = next(r for r in result['donors'] if r['actual_member_of_this_run'])
        self.assertEqual(member['planned_train_query_units_with_zero_exposure'], 19)

    def test_nonmember_leak_or_missing_actual_ledger_is_rejected(self):
        units, _, _ = gsfm_fixture()
        ledger = actual_ledger(units)
        holdout = next(i for i, row in enumerate(units) if row['split'] == 'holdout')
        ledger[holdout]['training_exposures'] = 1
        with self.assertRaisesRegex(ValueError, 'nonmember'):
            verify_exposures(ledger, units)
        ledger = actual_ledger(units)
        with self.assertRaisesRegex(ValueError, 'omits'):
            verify_exposures(ledger[1:], units)
        with self.assertRaisesRegex(ValueError, 'repeats'):
            verify_exposures(ledger + [ledger[0]], units)
        ledger[0]['training_exposures'] = None
        with self.assertRaisesRegex(ValueError, 'unobserved'):
            verify_exposures(ledger, units)

    def test_shadow_exposure_scope_cannot_count_target_training(self):
        units, _, _ = gsfm_fixture()
        with self.assertRaisesRegex(ValueError, 'other-scope'):
            verify_exposures(actual_ledger(units), units, scope='shadow')
        result = verify_exposures(actual_ledger(units, scope='shadow'), units, scope='shadow')
        self.assertEqual(result['actual_training_exposures'], 40)

    def test_gefm_raw_profiles_and_single_donor_sources_are_actually_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            units, roster, spec, _, _ = gefm_fixture(directory)
            result = validate_units(units, roster, spec)
            self.assertEqual(result['units'], 20)
            self.assertTrue(result['GEFM_source_profiles_verified'])
            self.assertEqual(sum(r['cells'] for r in result['site_role_counts']), 320)

    def test_gefm_cells_cannot_be_repeated_to_fill_a_probe_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            units, roster, spec, _, _ = gefm_fixture(directory)
            units[1]['cell_indices'][0] = units[0]['cell_indices'][0]
            with self.assertRaisesRegex(ValueError, 'duplicated'):
                validate_units(units, roster, spec)

    def test_gefm_claimed_profile_hash_cannot_hide_source_count_or_donor_changes(self):
        for change in ('counts', 'donor'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                units, roster, spec, data, path = gefm_fixture(directory)
                if change == 'counts':
                    data.X[0, 0] += 5
                    error = 'actual all-gene'
                else:
                    data.obs['canonical_subject_code'] = data.obs['canonical_subject_code'].astype(object)
                    data.obs.loc[data.obs_names[0], 'canonical_subject_code'] = 'another person'
                    error = 'another canonical donor'
                data.write_h5ad(path)
                with self.assertRaisesRegex(ValueError, error):
                    validate_units(units, roster, spec)

    def test_gefm_primary_assay_and_cell_type_conditions_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            units, roster, spec, data, path = gefm_fixture(directory)
            data.obs['assay'] = data.obs['assay'].astype(object)
            data.obs.loc[data.obs_names[0], 'assay'] = 'another assay'
            data.write_h5ad(path)
            with self.assertRaisesRegex(ValueError, 'mix assay'):
                validate_units(units, roster, spec)

    def test_gefm_four_probe_mean_and_actual_cell_presentations(self):
        with tempfile.TemporaryDirectory() as directory:
            units, _, spec, _, _ = gefm_fixture(directory)
            scores = score_rows(units)
            result = aggregate_scores(scores, units, spec)
            self.assertEqual([r['score'] for r in result], [1.5, 5.5])
            exposure = verify_exposures(actual_ledger(units), units)
            self.assertEqual(exposure['actual_training_exposures'], 8)
            self.assertEqual(exposure['actual_cell_presentations'], 128)


if __name__ == '__main__':
    unittest.main()
