"""Regression checks for dataset gates, using synthetic DNA and small cohorts."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from fedgfm_privacy.core.final_protocol import final_gate


def dna(number, length=10):
    bases = []
    for _ in range(length):
        bases.append('ACGT'[number % 4])
        number //= 4
    return ''.join(bases)


def fixture():
    repository = Path(__file__).resolve().parents[1]
    policy = json.loads((repository / 'configs/final_study.json').read_text())
    # Small synthetic fixtures exercise the gate without changing the real profile.
    roles = ('train', 'holdout', 'validation', 'shadow_train', 'shadow_holdout')
    policy.update(role_counts={role: 1 for role in roles}, minimum_nonmembers=1,
                  minimum_queried_members=1, minimum_donors_per_site=1)
    policy['gsfm'].update(query_loci=3, query_blocks=3, block_starts=[0, 100, 200],
                          candidate_loci=9, candidate_spacing=10, window_size=10)
    rows = []
    for donor, (site, role) in enumerate(zip(('AFR', 'AMR', 'EAS', 'EUR', 'SAS'), roles)):
        for locus, start in enumerate((0, 100, 200)):
            sequence = dna(donor * 3 + locus + 1)
            rows.append({'family': 'GSFM', 'site': site, 'donor_id': f'd{donor}',
                         'candidate_id': f'd{donor}:l{locus}', 'split': role,
                         'member': int(role in {'train', 'shadow_train'}),
                         'sequence': sequence, 'sequence_hash': hashlib.sha256(sequence.encode()).hexdigest(),
                         'chromosome': '1', 'start': start, 'end': start + 10, 'haplotype': 0})
    return {'final_policy': policy}, rows, copy.deepcopy(rows)


def issues(config, rows, queries):
    return final_gate(config, rows=rows, queries=queries)['blocking_issues']


def set_coordinates(rows, starts):
    for index, row in enumerate(rows):
        row.update(start=starts[index % 3], end=starts[index % 3] + 10)


def test_valid_distinct_shared_loci_and_blocks_pass():
    config, rows, queries = fixture()
    assert not issues(config, rows, queries)


def test_duplicate_queries_cannot_inflate_query_budget():
    config, rows, queries = fixture()
    queries = [row for row in queries if row['candidate_id'].endswith('l0') for _ in range(3)]
    result = final_gate(config, rows=rows, queries=queries)
    assert result['status'] == 'blocked'
    assert any('duplicate candidate IDs' in message for message in result['blocking_issues'])
    assert any('query budgets' in message for message in result['blocking_issues'])


def test_unknown_query_is_rejected_even_when_known_query_budgets_are_complete():
    config, rows, queries = fixture()
    queries.append({**queries[0], 'candidate_id': 'not-in-manifest'})
    assert any('unknown candidate IDs' in message for message in issues(config, rows, queries))


@pytest.mark.parametrize(('field', 'value'), [
    ('donor_id', 'invented-person'), ('site', 'invented-site'), ('split', 'holdout'),
    ('member', 0), ('sequence_hash', 'stale-hash'), ('family', 'GEFM'),
])
def test_query_identity_role_and_hash_must_match_manifest(field, value):
    config, rows, queries = fixture()
    queries[0][field] = value
    assert any('metadata or sequence hash differs' in message for message in issues(config, rows, queries))


def test_query_missing_required_identity_field_is_rejected():
    config, rows, queries = fixture()
    del queries[0]['donor_id']
    assert any('metadata or sequence hash differs' in message for message in issues(config, rows, queries))


@pytest.mark.parametrize(('field', 'value'), [('start', 1), ('end', 11), ('haplotype', 1),
                                            ('sequence', 'AAAAAAAAAA')])
def test_query_coordinates_and_content_cannot_change_under_the_same_id(field, value):
    config, rows, queries = fixture()
    queries[0][field] = value
    assert any('content or coordinates differ' in message for message in issues(config, rows, queries))


def test_distinct_ids_at_one_locus_do_not_count_as_distinct_loci():
    config, rows, _ = fixture()
    set_coordinates(rows, [0, 0, 200])
    for index, row in enumerate(rows):
        row['haplotype'] = int(index % 3 == 1)
    messages = issues(config, rows, copy.deepcopy(rows))
    assert any('distinct query locus count' in message for message in messages)
    assert any('haplotype count per locus' in message for message in messages)


def test_three_loci_in_one_block_do_not_meet_three_block_requirement():
    config, rows, _ = fixture()
    set_coordinates(rows, [0, 10, 20])
    assert any('number of blocks' in message for message in issues(config, rows, copy.deepcopy(rows)))


def test_overlapping_query_windows_are_rejected():
    config, rows, _ = fixture()
    config['final_policy']['gsfm']['candidate_spacing'] = 5
    set_coordinates(rows, [0, 5, 200])
    assert any('overlap within a donor' in message for message in issues(config, rows, copy.deepcopy(rows)))


def test_query_window_must_be_in_predeclared_candidate_grid():
    config, rows, _ = fixture()
    set_coordinates(rows, [0, 50, 200])
    assert any('outside the predeclared candidate windows' in message
               for message in issues(config, rows, copy.deepcopy(rows)))


def test_coordinate_span_must_match_frozen_window_size():
    config, rows, _ = fixture()
    for row in rows:
        row['end'] -= 1
        row['sequence'] = row['sequence'][:-1]
        row['sequence_hash'] = hashlib.sha256(row['sequence'].encode()).hexdigest()
    assert any('coordinate length differs' in message for message in issues(config, rows, copy.deepcopy(rows)))


def test_sequence_length_must_match_coordinates():
    config, rows, _ = fixture()
    for row in rows:
        row['sequence'] = row['sequence'][:-1]
        row['sequence_hash'] = hashlib.sha256(row['sequence'].encode()).hexdigest()
    assert any('sequence length differs' in message for message in issues(config, rows, copy.deepcopy(rows)))


def test_matching_manifest_and_query_still_need_actual_sequence_hash():
    config, rows, _ = fixture()
    rows[0]['sequence'] = 'TTTTTTTTTT'
    assert any('does not match its content hash' in message
               for message in issues(config, rows, copy.deepcopy(rows)))
