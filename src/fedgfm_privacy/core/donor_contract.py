"""Donor-level data, fixed score aggregation, and actual exposure contracts.

Planned donor roles are never silently promoted to observed training use.
Shared GSFM windows are reported, while a complete donor package is the
candidate identity. GEFM cells are checked against raw-count source files.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path

from .donor_roles import ROLES, validate_donor_roles


LABELS = ('split', 'evaluation_scope', 'target_member', 'shadow_member', 'target_in_training', 'member')
SCORE_GROUP_FIELDS = ('run_id', 'round', 'attack', 'seed', 'backbone', 'defense', 'experiment_id',
                      'training_protocol', 'training_donor_fraction', 'checkpoint_id',
                      'cohort', 'control', 'observation', 'protocol_fingerprint', 'data_condition')
FULL_GSFM_REPRESENTATION = 'actual_phased_explicit_alleles'
FULL_HAPLOTYPE_CONTRACT_VERSION = 1
FULL_GSFM_LENGTH_POLICY = 'preserve_actual_allele_length_no_truncation'
FULL_GSFM_COUNT_FIELDS = ('applied_variant_count', 'applied_snp_count',
                          'applied_indel_count', 'applied_mnv_count')


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _digest(value, description):
    value = str(value).lower()
    if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(f'{description} must be a SHA256 digest')
    return value


def raw_cell_profile_hash(gene_axis_sha256, indices, values):
    """Hash canonical sparse raw counts, matching the local Census inspection.

    The gene axis is the lexicographically sorted list of unique feature IDs.
    Zero entries are omitted; indices are increasing and refer to that axis.
    Raw counts must be finite, positive integer-valued measurements.
    """
    gene_axis_sha256 = _digest(gene_axis_sha256, 'gene_axis_sha256')
    indices, values = list(indices), list(values)
    if len(indices) != len(values):
        raise ValueError('Sparse profile indices/values have different lengths')
    if not indices:
        raise ValueError('Empty raw profiles cannot fill a donor query budget')
    if any(isinstance(v, bool) or int(v) != v or int(v) < 0 for v in indices):
        raise ValueError('Sparse profile indices must be nonnegative integers')
    indices = [int(v) for v in indices]
    if any(a >= b for a, b in zip(indices, indices[1:])):
        raise ValueError('Canonical sparse indices must be unique and sorted')
    values = [float(v) for v in values]
    if any(not math.isfinite(v) or v <= 0 or not v.is_integer() for v in values):
        raise ValueError('Cell profiles require finite positive integer raw counts; omit zeros')
    h = hashlib.sha256(gene_axis_sha256.encode('ascii'))
    h.update(struct.pack('<' + 'q' * len(indices), *indices))
    h.update(struct.pack('<' + 'd' * len(values), *values))
    return h.hexdigest()


def probe_profile_hash(cell_hashes):
    hashes = [_digest(v, 'cell_profile_hash') for v in cell_hashes]
    return hashlib.sha256(''.join(sorted(hashes)).encode('ascii')).hexdigest()


def donor_profile_package_hash(cell_hashes):
    return _hash({'family': 'GEFM', 'cell_profiles': sorted(_digest(v, 'cell_profile_hash') for v in cell_hashes)})


def _normalized_roster(roster):
    result = []
    for original in roster:
        row = dict(original)
        if isinstance(row.get('donor_aliases'), str):
            row['donor_aliases'] = json.loads(row['donor_aliases'])
        for field in ('member', 'target_member', 'shadow_member'):
            if field in row:
                value = row[field]
                row[field] = None if value in ('', None) else int(value)
        for field in ('target_in_training', 'shadow_in_training'):
            if isinstance(row.get(field), str):
                if row[field].lower() not in {'true', 'false', '1', '0'}:
                    raise ValueError(f'Invalid boolean roster field: {field}')
                row[field] = row[field].lower() in {'true', '1'}
        if row.get('evaluation_scope') == '':
            row['evaluation_scope'] = None
        result.append(row)
    validate_donor_roles(result)
    return result


def _integer(value, description, *, minimum=0):
    if isinstance(value, bool):
        raise ValueError(f'{description} must be an integer count')
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{description} must be an integer count') from error
    if not math.isfinite(number) or number != int(number) or number < minimum:
        raise ValueError(f'{description} must be an integer >= {minimum}')
    return int(number)


def _aggregation(protocol, family):
    value = protocol.get(family.lower(), {}).get('aggregation', protocol.get('aggregation'))
    if isinstance(value, dict):
        value = value.get(family)
    accepted = {'GSFM': {'mean_haplotype_then_mean_locus'},
                'GEFM': {'mean_four_probe_scores', 'mean_probe_scores', 'mean_probe'}}
    if value not in accepted[family]:
        raise ValueError('The protocol must freeze the supported donor mean aggregation before target scores')
    return value


def _score_field(field, value):
    if field in {'member', 'target_member', 'shadow_member'}:
        if value in ('', None):
            return None
        number = _integer(value, field)
        if number not in (0, 1):
            raise ValueError('Membership labels must be binary')
        return number
    if field == 'target_in_training' and isinstance(value, str):
        if value.lower() not in {'true', 'false', '1', '0'}:
            raise ValueError('Invalid target_in_training score metadata')
        return value.lower() in {'true', '1'}
    return value


def _verify_gefm_sources(units, protocol):
    """Read source obs and raw profiles in bounded chunks, one file at a time."""
    import anndata
    import numpy as np
    from scipy import sparse
    spec = protocol.get('gefm', {})
    donor_column = spec.get('canonical_donor_column', 'canonical_subject_code')
    by_file, axes = defaultdict(list), set()
    for unit in units.values():
        by_file[str(Path(unit['h5ad_path']).resolve())].append(unit)
    seen_physical, conditions = set(), defaultdict(lambda: defaultdict(set))
    for filename, group in sorted(by_file.items()):
        data = anndata.read_h5ad(filename, backed='r')
        try:
            if donor_column not in data.obs:
                raise ValueError(f'H5AD lacks canonical donor metadata column {donor_column}')
            gene_ids = np.asarray(data.var['feature_id'] if 'feature_id' in data.var else data.var_names, dtype=str)
            if len(gene_ids) != len(set(gene_ids)):
                raise ValueError('Raw-count source contains duplicate gene IDs')
            order = np.argsort(gene_ids)
            gene_axis = hashlib.sha256('\n'.join(gene_ids[order]).encode()).hexdigest()
            axes.add(gene_axis)
            requested = {}
            for unit in group:
                for index, cell, digest in zip(unit['cell_indices'], unit['cell_ids'], unit['cell_profile_hashes']):
                    if index >= data.n_obs:
                        raise ValueError('Cell index is outside the raw-count source')
                    if str(data.obs_names[index]) != cell:
                        raise ValueError('Probe cell ID disagrees with the source H5AD cell index')
                    obs = data.obs.iloc[index]
                    if str(obs[donor_column]) != unit['donor_id']:
                        raise ValueError('A probe includes cells from another canonical donor')
                    for field in ('assay', 'cell_type'):
                        if field in data.obs:
                            conditions[unit['site']][field].add(str(obs[field]))
                            if field in unit and str(unit[field]) != str(obs[field]):
                                raise ValueError('Probe technical metadata disagree with actual source cells')
                    physical = ('census', str(obs['soma_joinid'])) if 'soma_joinid' in data.obs else (
                        str(obs.get('dataset_id', filename)), cell)
                    if physical in seen_physical:
                        raise ValueError('The same source cell appears in multiple probes/files')
                    seen_physical.add(physical)
                    requested[index] = digest
            indices = sorted(requested)
            for offset in range(0, len(indices), 512):
                chunk = indices[offset:offset + 512]
                matrix = sparse.csr_matrix(data.X[chunk, :])[:, order].tocsr()
                matrix.sum_duplicates()
                matrix.eliminate_zeros()
                matrix.sort_indices()
                for local, index in enumerate(chunk):
                    left, right = matrix.indptr[local:local + 2]
                    actual = raw_cell_profile_hash(gene_axis, matrix.indices[left:right], matrix.data[left:right])
                    if actual != requested[index]:
                        raise ValueError('Cell profile hash disagrees with actual all-gene raw counts')
        finally:
            data.file.close()
    if spec.get('require_common_gene_axis', True) and len(axes) != 1:
        raise ValueError('GEFM raw-count gene axes differ between sites')
    if str(spec.get('primary_condition', '')).startswith('one_exact_assay_and_cell_type'):
        for values in conditions.values():
            if any(len(values[field]) != 1 for field in ('assay', 'cell_type')):
                raise ValueError('Primary GEFM cells mix assay/cell types within one site')
            if next(iter(values['cell_type'])).strip().lower() in {'unknown', 'na', 'nan', 'none', ''}:
                raise ValueError('Unknown cell types cannot enter the primary donor query budget')
    return sorted(axes)


def _source_file(path_value, expected_hash, description):
    if not str(path_value or '').strip():
        raise ValueError(f'Full-allele GSFM requires {description} source provenance')
    path = Path(path_value).expanduser().resolve()
    expected = _digest(expected_hash, description + ' SHA256')
    actual = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            actual.update(block)
    if actual.hexdigest() != expected:
        raise ValueError(f'Full-allele GSFM {description} source hash changed')
    return {'path': str(path), 'sha256': expected, 'bytes': path.stat().st_size}


def _verify_full_gsfm_sources(units, protocol, references):
    """Reconstruct each locus again from actual phased VCF calls and FASTA.

    Unit strings have already been independently hashed. Comparing those hashes
    to source-derived sequences checks alleles and indel lengths without keeping
    another copy of every donor's DNA in memory at the same time.
    """
    import pysam
    from .phased_haplotypes import reconstruct_locus
    spec = protocol['gsfm']
    if spec.get('sequence_length_policy') != FULL_GSFM_LENGTH_POLICY:
        raise ValueError('Full-allele GSFM must preserve actual allele lengths without truncation')
    vcf_record = _source_file(spec.get('source_vcf_path'), spec.get('source_vcf_sha256'), 'VCF')
    fasta_record = _source_file(spec.get('source_fasta_path'), spec.get('source_fasta_sha256'), 'FASTA')
    vcf_index = _source_file(vcf_record['path'] + '.tbi', spec.get('source_vcf_index_sha256'), 'VCF index')
    fasta_index = _source_file(fasta_record['path'] + '.fai', spec.get('source_fasta_index_sha256'), 'FASTA index')
    groups = defaultdict(list)
    for row in units.values():
        if row.get('source_donor_id') != row['donor_id']:
            raise ValueError('Full-allele GSFM source donor must match the canonical VCF donor identity')
        groups[row['chromosome'], row['start'], row['end']].append(row)
    audit_totals, lengths = Counter(), []
    with pysam.VariantFile(vcf_record['path']) as vcf, pysam.FastaFile(fasta_record['path']) as fasta:
        for locus, rows in sorted(groups.items()):
            donors = sorted({row['source_donor_id'] for row in rows})
            actual = reconstruct_locus(vcf, fasta, *locus, donors)
            reference_hash = hashlib.sha256(actual['reference_sequence'].encode('ascii')).hexdigest()
            if reference_hash != references[locus][1]:
                raise ValueError('Full-allele GSFM reference sequence differs from actual source FASTA')
            by_donor = {donor: i for i, donor in enumerate(donors)}
            for row in rows:
                index, haplotype = by_donor[row['source_donor_id']], row['haplotype']
                expected = actual['sequences'][index][haplotype]
                if (len(expected) != row['sequence_length']
                        or hashlib.sha256(expected.encode('ascii')).hexdigest() != row['sequence_hash']):
                    raise ValueError('Full-allele GSFM DNA differs from actual phased source VCF alleles')
                counts = actual['per_haplotype_counts'][index][haplotype]
                if any(row[field] != counts[field] for field in FULL_GSFM_COUNT_FIELDS):
                    raise ValueError('Full-allele GSFM applied variant counts differ from source reconstruction')
                lengths.append(len(expected))
            for field, count in actual['variant_audit'].items():
                if field not in {'sequence_length_min', 'sequence_length_max', 'donors'}:
                    audit_totals[field] += count
    return {'GSFM_full_allele_sources_verified': True,
        'GSFM_representation': FULL_GSFM_REPRESENTATION,
        'GSFM_sequence_length_policy': FULL_GSFM_LENGTH_POLICY,
        'GSFM_source_files': {'vcf': vcf_record, 'vcf_index': vcf_index,
                             'fasta': fasta_record, 'fasta_index': fasta_index},
        'GSFM_source_reconstructed_loci': len(groups),
        'GSFM_source_variant_audit': dict(audit_totals),
        'GSFM_actual_sequence_length': {'minimum': min(lengths), 'maximum': max(lengths),
            'slots_different_from_reference_span': sum(row['sequence_length'] != row['end'] - row['start']
                                                       for row in units.values())}}


def _validate_and_index(unit_rows, roster, protocol, verify_gefm_files):
    roster = _normalized_roster(roster)
    people = {}
    for row in roster:
        key = str(row['donor_id']), str(row['site'])
        if key in people:
            raise ValueError('Donor roster repeats a donor/site package')
        people[key] = row
    units, by_person, families = {}, defaultdict(list), set()
    hash_owners, hash_roles = defaultdict(set), defaultdict(set)
    physical_cells, cell_hashes = set(), set()
    references = {}
    for original in unit_rows:
        row = dict(original)
        candidate = str(row.get('candidate_id', '')).strip()
        if not candidate or candidate in units:
            raise ValueError('Duplicate or missing candidate ID in data units')
        family = str(row.get('family', '')).upper()
        if family not in {'GSFM', 'GEFM'}:
            raise ValueError('Each unit must declare GSFM or GEFM family')
        families.add(family)
        key = str(row.get('donor_id', '')), str(row.get('site', ''))
        person = people.get(key)
        if person is None:
            raise ValueError('A unit donor/site is absent from the canonical donor roster')
        for field in LABELS:
            if field not in row or row[field] != person.get(field):
                raise ValueError(f'Unit membership labels disagree with the canonical roster: {field}')
        if row.get('package_fingerprint') != person['package_fingerprint']:
            raise ValueError('Unit and roster donor-package fingerprints differ')
        if row.get('actual_training_exposures') is not None:
            raise ValueError('Dataset units cannot substitute an exposure claim for a separate actual ledger')
        if family == 'GSFM':
            spec = protocol.get('gsfm', {})
            full_alleles = spec.get('representation') == FULL_GSFM_REPRESENTATION
            row['start'] = _integer(row.get('start'), 'window start')
            row['end'] = _integer(row.get('end'), 'window end', minimum=1)
            row['haplotype'] = _integer(row.get('haplotype'), 'haplotype')
            if row['haplotype'] not in (0, 1):
                raise ValueError('Two biological haplotypes use indices 0 and 1')
            row['chromosome'] = str(row.get('chromosome', ''))
            width = _integer(spec.get('window_size'), 'GSFM window size', minimum=1)
            if row['end'] - row['start'] != width:
                raise ValueError('GSFM coordinates do not have the fixed window length')
            if row.get('locus_id') != f"{row['chromosome']}:{row['start']}-{row['end']}":
                raise ValueError('GSFM locus ID disagrees with its coordinates')
            sequence, reference = row.get('sequence'), row.get('reference_sequence')
            if not isinstance(sequence, str) or not isinstance(reference, str):
                raise ValueError('Actual DNA and reference_sequence are required, not metadata-only hashes')
            if full_alleles:
                if (row.get('representation') != FULL_GSFM_REPRESENTATION
                        or spec.get('sequence_length_policy') != FULL_GSFM_LENGTH_POLICY
                        or spec.get('model_truncation_allowed', False) is not False):
                    raise ValueError('Full-allele GSFM needs its explicit representation and no-truncation policy')
                row['sequence_length'] = _integer(row.get('sequence_length'), 'actual sequence length', minimum=1)
                if (len(reference) != width or len(sequence) != row['sequence_length']
                        or set(sequence) - set('ACGT') or set(reference) - set('ACGT')):
                    raise ValueError('Actual full-allele DNA length/ACGT content disagrees with reference coordinates or sequence_length')
                if 'nonreference_snp_count' in row:
                    raise ValueError('Full-allele GSFM uses applied variant counts, not SNP-only Hamming counts')
                for field in FULL_GSFM_COUNT_FIELDS:
                    row[field] = _integer(row.get(field), field)
                if row['applied_variant_count'] != sum(row[field] for field in FULL_GSFM_COUNT_FIELDS[1:]):
                    raise ValueError('Applied SNP/indel/MNV counts do not sum to applied variant count')
            else:
                if row.get('representation') == FULL_GSFM_REPRESENTATION:
                    raise ValueError('Full-allele inputs require an explicitly full-allele GSFM protocol')
                if (len(sequence) != width or len(reference) != width or set(sequence) - set('ACGT')
                        or set(reference) - set('ACGT')):
                    raise ValueError('Actual GSFM sequence/reference must be fixed-length ACGT strings')
            actual = hashlib.sha256(sequence.encode('ascii')).hexdigest()
            if actual != _digest(row.get('sequence_hash'), 'sequence_hash'):
                raise ValueError('Actual DNA sequence disagrees with sequence_hash')
            assembly = str(row.get('assembly', spec.get('assembly', protocol.get('assembly', ''))))
            if not assembly:
                raise ValueError('Declare GSFM reference assembly')
            row['assembly'] = assembly
            locus = row['chromosome'], row['start'], row['end']
            reference_digest = hashlib.sha256(reference.encode('ascii')).hexdigest()
            if references.setdefault(locus, (assembly, reference_digest)) != (assembly, reference_digest):
                raise ValueError('Donors do not share the same reference at the same locus')
            if not full_alleles and 'nonreference_snp_count' in row and _integer(row['nonreference_snp_count'], 'nonreference SNP count') != sum(a != b for a, b in zip(sequence, reference)):
                raise ValueError('Nonreference SNP count disagrees with the actual sequence')
            if _integer(row.get('n_cells', 0), 'GSFM n_cells') != 0:
                raise ValueError('GSFM windows must not be counted as cells')
            hash_owners[actual].add(key[0])
            hash_roles[actual].add(row['split'])
            row.pop('sequence')
            row.pop('reference_sequence')
        else:
            spec = protocol.get('gefm', {})
            n = _integer(spec.get('cells_per_probe'), 'cells per probe', minimum=1)
            row['n_cells'] = _integer(row.get('n_cells'), 'probe n_cells', minimum=1)
            row['probe_index'] = _integer(row.get('probe_index'), 'probe index')
            if row['n_cells'] != n:
                raise ValueError('GEFM probe size differs from the frozen cell budget')
            for field in ('cell_ids', 'cell_indices', 'cell_profile_hashes'):
                if not isinstance(row.get(field), (list, tuple)) or len(row[field]) != n:
                    raise ValueError(f'Each probe needs exactly n_cells values in {field}')
            row['cell_ids'] = [str(c) for c in row['cell_ids']]
            row['cell_indices'] = [_integer(c, 'cell index') for c in row['cell_indices']]
            row['cell_profile_hashes'] = [_digest(c, 'cell_profile_hash') for c in row['cell_profile_hashes']]
            if not str(row.get('h5ad_path', '')).strip():
                raise ValueError('GEFM probes need the raw-count H5AD source')
            row['h5ad_path'] = str(Path(row['h5ad_path']).resolve())
            for index, digest in zip(row['cell_indices'], row['cell_profile_hashes']):
                physical = row['h5ad_path'], index
                if physical in physical_cells or digest in cell_hashes:
                    raise ValueError('A cell or identical profile is duplicated within/across probes or donors')
                physical_cells.add(physical)
                cell_hashes.add(digest)
            if probe_profile_hash(row['cell_profile_hashes']) != row.get('profile_hash'):
                raise ValueError('Probe profile hash disagrees with its constituent cell profiles')
        units[candidate] = row
        by_person[key].append(row)
    if len(families) != 1 or not units:
        raise ValueError('Validate exactly one nonempty family per donor dataset')
    family = next(iter(families))
    if protocol.get('family', family) != family:
        raise ValueError('Protocol family and data family disagree')
    if set(by_person) != set(people):
        raise ValueError('One or more roster donors lack their fixed query budget')
    _aggregation(protocol, family)
    sites_by_donor = defaultdict(set)
    for donor, site in people:
        sites_by_donor[donor].add(site)
    if protocol.get('one_site_per_donor', True) and any(len(v) != 1 for v in sites_by_donor.values()):
        raise ValueError('Select one primary site per canonical donor before freezing query budgets')
    common_loci, homozygous_slots = None, 0
    for key, rows in by_person.items():
        person = people[key]
        if family == 'GSFM':
            spec = protocol['gsfm']
            loci = defaultdict(list)
            for row in rows:
                loci[row['chromosome'], row['start'], row['end']].append(row)
            required_loci = _integer(spec.get('loci'), 'loci per donor', minimum=1)
            if len(loci) != required_loci or any(len(v) != 2 or {r['haplotype'] for r in v} != {0, 1} for v in loci.values()):
                raise ValueError('Each donor needs the same fixed loci and both haplotypes exactly once')
            if _integer(spec.get('haplotypes_per_locus'), 'haplotypes per locus', minimum=1) != 2:
                raise ValueError('This donor contract uses both biological haplotypes per locus')
            if common_loci is None:
                common_loci = set(loci)
            elif set(loci) != common_loci:
                raise ValueError('GSFM member/nonmember donors do not share the same query loci')
            ordered = sorted(loci)
            if any(a[0] == b[0] and a[2] > b[1] for a, b in zip(ordered, ordered[1:])):
                raise ValueError('GSFM query windows overlap')
            blocks = spec.get('block_starts')
            if spec.get('blocks'):
                if not blocks:
                    raise ValueError('Declare block_starts to verify the frozen GSFM block budget')
                seen_blocks = {max((i for i, start in enumerate(blocks) if locus[1] >= int(start)), default=-1) for locus in loci}
                if -1 in seen_blocks or len(seen_blocks) < int(spec['blocks']):
                    raise ValueError('GSFM query loci do not cover the declared blocks')
            assemblies = {r['assembly'] for r in rows}
            if len(assemblies) != 1:
                raise ValueError('One donor package mixes genome assemblies')
            package = _hash({'assembly': next(iter(assemblies)), 'loci': [[chrom, start, end,
                sorted(r['sequence_hash'] for r in loci[chrom, start, end])] for chrom, start, end in ordered]})
            homozygous_slots += sum(len({r['sequence_hash'] for r in v}) == 1 for v in loci.values())
        else:
            spec = protocol['gefm']
            probes = _integer(spec.get('probes_per_donor'), 'probes per donor', minimum=1)
            if len(rows) != probes or {r['probe_index'] for r in rows} != set(range(probes)):
                raise ValueError('GEFM requires each fixed probe exactly once per donor')
            hashes = [h for row in rows for h in row['cell_profile_hashes']]
            if len(hashes) != int(spec.get('cells_per_donor', probes * spec['cells_per_probe'])):
                raise ValueError('GEFM donor cell budget differs from the frozen protocol')
            package = donor_profile_package_hash(hashes)
        if package != person['package_fingerprint']:
            raise ValueError('Actual query content disagrees with the complete donor-package fingerprint')
    gene_axes = _verify_gefm_sources(units, protocol) if family == 'GEFM' and verify_gefm_files else None
    full_allele_source_audit = (_verify_full_gsfm_sources(units, protocol, references)
        if family == 'GSFM' and protocol['gsfm'].get('representation') == FULL_GSFM_REPRESENTATION else None)
    role_groups = defaultdict(list)
    for (donor, site), rows in by_person.items():
        role_groups[site, people[donor, site]['split']].append(rows)
    stats = [{'site': site, 'split': role, 'donors': len(groups),
              'query_units': sum(map(len, groups)),
              'cells': sum(r.get('n_cells', 0) for rows in groups for r in rows)}
             for (site, role), groups in sorted(role_groups.items())]
    report = {'status': 'donor_query_content_validated_actual_training_not_run', 'family': family,
        'donors': len(sites_by_donor), 'donor_site_packages': len(by_person), 'units': len(units),
        'same_canonical_donor_crosses_roles': False, 'same_query_budget_all_roles': True,
        'actual_training_exposures': None, 'actual_cell_presentations': None,
        'training_exposure_verified': False, 'training_ready': False, 'site_role_counts': stats,
        'aggregation': _aggregation(protocol, family), 'GEFM_source_profiles_verified': family == 'GEFM' and verify_gefm_files,
        'gene_axis_sha256': gene_axes}
    if family == 'GSFM':
        shared = {h for h, owners in hash_owners.items() if len(owners) > 1}
        cross_roles = {h for h in shared if len(hash_roles[h]) > 1}
        report['shared_windows'] = {'distinct_shared_sequence_hashes': len(shared),
            'window_slots_with_other_donor_identical_content': sum(r['sequence_hash'] in shared for r in units.values()),
            'window_slots_with_cross_role_shared_content': sum(r['sequence_hash'] in cross_roles for r in units.values()),
            'cross_role_partial_window_sharing_allowed': True,
            'donor_locus_homozygous_pairs': homozygous_slots,
            'complete_donor_package_duplicates_allowed': False}
        if full_allele_source_audit is not None:
            report.update(full_allele_source_audit)
    return report, units, people


def validate_units(units, roster, protocol, *, verify_gefm_files=True):
    """Validate actual DNA or raw count source values, not only claimed hashes."""
    return _validate_and_index(units, roster, protocol, verify_gefm_files)[0]


def _roster_from_units(units):
    people = {}
    for row in units:
        key = row['donor_id'], row['site']
        base = {k: row[k] for k in ('donor_id', 'site', 'package_fingerprint', *LABELS)}
        if key in people and people[key] != base:
            raise ValueError('Unit rows disagree about canonical donor labels')
        people[key] = base
    return list(people.values())


def aggregate_scores(scores, units, protocol, *, scope='target'):
    """Require a complete frozen score grid and emit one mean score per donor."""
    if scope not in {'target', 'shadow'}:
        raise ValueError('Membership score scope must be target or shadow')
    units = list(units)
    _, index, people = _validate_and_index(units, _roster_from_units(units), protocol, True)
    family = next(iter(index.values()))['family']
    expected = {key for key, row in index.items() if row['evaluation_scope'] == scope}
    if not expected:
        raise ValueError('The frozen units lack the requested membership evaluation scope')
    scores = [dict(r) for r in scores]
    if not scores:
        raise ValueError('No query scores were supplied')
    fields = protocol.get('score_group_fields', [f for f in SCORE_GROUP_FIELDS if any(f in r for r in scores)])
    if not {'run_id', 'round', 'attack'} <= set(fields):
        raise ValueError('Every score group must declare run_id, round and attack')
    protected = {'cohort', 'control', 'observation', 'protocol_fingerprint', 'data_condition'}
    if any(any(f in r for r in scores) and f not in fields for f in protected):
        raise ValueError('Score grouping cannot omit observed cohort, control, condition or protocol metadata')
    if any(any(f not in r or r[f] in ('', None) for f in fields) for r in scores):
        raise ValueError('Score group metadata is missing or inconsistent between rows')
    groups = defaultdict(dict)
    for row in scores:
        candidate = str(row.get('candidate_id', ''))
        original = index.get(candidate)
        if original is None:
            raise ValueError('Unknown score candidate ID')
        if original['evaluation_scope'] != scope:
            raise ValueError('Validation or another FL scope cannot enter this membership score table')
        for f in ('family', 'donor_id', 'site', *LABELS):
            if f in row and _score_field(f, row[f]) != original[f]:
                raise ValueError('Score metadata or membership label disagrees with the frozen unit')
        if row.get('score_direction', 'larger_is_member') != 'larger_is_member':
            raise ValueError('Score orientation must be frozen; target labels cannot flip score direction')
        try:
            value = float(row['score'])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError('Every query needs a numeric score') from error
        if not math.isfinite(value):
            raise ValueError('Query scores must be finite')
        key = tuple(str(row[f]) for f in fields)
        if candidate in groups[key]:
            raise ValueError('A query score is duplicated within one run/round/attack')
        groups[key][candidate] = value
    result = []
    for key, values in sorted(groups.items()):
        if set(values) != expected:
            raise ValueError('Missing query IDs or donor coverage in a frozen score group')
        by_person = defaultdict(list)
        for candidate, value in values.items():
            row = index[candidate]
            by_person[row['donor_id'], row['site']].append((row, value))
        for person_key, rows in sorted(by_person.items()):
            if family == 'GSFM':
                loci = defaultdict(list)
                for row, value in rows:
                    loci[row['locus_id']].append(value)
                donor_score = math.fsum(math.fsum(v) / len(v) for v in loci.values()) / len(loci)
            else:
                donor_score = math.fsum(value for _, value in rows) / len(rows)
            person = people[person_key]
            result.append({**dict(zip(fields, key)), 'family': family,
                'donor_id': person_key[0], 'site': person_key[1],
                **{f: person[f] for f in LABELS}, 'score': donor_score,
                'query_units': len(rows), 'aggregation': _aggregation(protocol, family),
                'score_direction': 'larger_is_member', 'training_exposure_verified': False,
                'label_status': 'planned_role_until_actual_training_exposure_is_verified'})
    return result


def verify_exposures(exposure_rows, units, scope='target'):
    """Verify one cumulative actual ledger, including explicit off-role zeros.

    ``None`` is the honest not-run state. An empty, partial, duplicated or mixed
    planned/actual ledger cannot establish membership. At least one query unit
    of every planned train donor must have actually been used; other donors
    must have zero use in that particular target/shadow FL run.
    """
    if scope not in {'target', 'shadow'}:
        raise ValueError('Exposure scope must be target or shadow')
    units = list(units)
    roster = _roster_from_units(units)
    validate_donor_roles(roster)
    index = {r['candidate_id']: r for r in units}
    if len(index) != len(units) or not index:
        raise ValueError('Exposure verification needs unique nonempty frozen query IDs')
    if exposure_rows is None:
        return {'status': 'not_run', 'scope': scope, 'training_exposure_verified': False,
                'actual_training_exposures': None, 'actual_cell_presentations': None,
                'donors': [{ 'donor_id': r['donor_id'], 'site': r['site'],
                             'training_exposures': None, 'cell_presentations': None} for r in roster]}
    rows, ledger = list(exposure_rows), {}
    if not rows:
        raise ValueError('An empty actual exposure ledger is missing evidence, not a not-run declaration')
    runs = {str(r['run_id']) for r in rows if 'run_id' in r}
    if len(runs) > 1 or (runs and any('run_id' not in r for r in rows)):
        raise ValueError('Verify one complete cumulative FL run ledger at a time')
    for row in rows:
        candidate = row.get('candidate_id')
        if candidate not in index or candidate in ledger:
            raise ValueError('Exposure ledger repeats or invents a query unit')
        if row.get('ledger_kind', 'actual_cumulative') != 'actual_cumulative':
            raise ValueError('Planned exposures cannot prove actual training use')
        if 'training_exposures' not in row:
            raise ValueError('Actual cumulative training_exposures are missing')
        for field in ('donor_id', 'site'):
            if field in row and row[field] != index[candidate][field]:
                raise ValueError('Exposure ledger donor metadata disagrees with the frozen unit')
        ledger[candidate] = None if row['training_exposures'] is None else _integer(row['training_exposures'], 'training_exposures')
    if set(ledger) != set(index):
        raise ValueError('Exposure ledger omits units; missing counts cannot silently become zero')
    if all(v is None for v in ledger.values()):
        return verify_exposures(None, units, scope)
    if any(v is None for v in ledger.values()):
        raise ValueError('Actual exposure ledger contains unobserved/missing counters')
    active = 'train' if scope == 'target' else 'shadow_train'
    donor_totals, donor_cells, donor_roles, unobserved = Counter(), Counter(), {}, Counter()
    per_unit = []
    for candidate, unit in index.items():
        count = ledger[candidate]
        if unit['split'] != active and count:
            raise ValueError('A nonmember/validation/other-scope donor was used in this FL training run')
        key = unit['donor_id'], unit['site']
        donor_roles[key] = unit['split']
        donor_totals[key] += count
        cell_presentations = count * _integer(unit.get('n_cells', 0), 'n_cells')
        donor_cells[key] += cell_presentations
        unobserved[key] += int(unit['split'] == active and count == 0)
        per_unit.append({'candidate_id': candidate, 'donor_id': key[0], 'site': key[1],
                         'training_exposures': count, 'cell_presentations': cell_presentations})
    if any(role == active and donor_totals[key] == 0 for key, role in donor_roles.items()):
        raise ValueError('A planned train donor has no actual training use; do not silently relabel it')
    donors = [{'donor_id': d, 'site': site, 'training_exposures': donor_totals[d, site],
               'cell_presentations': donor_cells[d, site], 'actual_member_of_this_run': int(donor_totals[d, site] > 0),
               'planned_train_query_units_with_zero_exposure': unobserved[d, site]}
              for d, site in sorted(donor_roles)]
    return {'status': 'actual_cumulative_exposures_verified', 'scope': scope,
            'training_exposure_verified': True, 'actual_training_exposures': sum(ledger.values()),
            'actual_cell_presentations': sum(donor_cells.values()), 'units': per_unit, 'donors': donors,
            'membership_definition': 'at_least_one_datum_from_this_donor_was_actually_used_in_this_FL_run'}
