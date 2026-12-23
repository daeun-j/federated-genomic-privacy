"""Source, role, duplicate and metadata checks."""
from collections import defaultdict
from pathlib import Path
import json

from .common import digest, save, script
from fedgfm_privacy.core.io import read_records, write_records


def audit_sources(root, paths, *, similarity=False):
    from fedgfm_privacy.core.native_preflight import validate_rows
    from fedgfm_privacy.core.adaptive_attacks import metadata_only, mixture_rows
    from fedgfm_privacy.core.statistics import evaluate_groups
    from .setup import helper
    import joblib
    from statistics import mean
    report = {}
    for family, arm in paths['arms'].items():
        manifest = Path(paths['data_root']) / arm / 'candidates.jsonl.gz'
        values = read_records(manifest)
        summary = validate_rows(values)
        # Exact source content and physical-cell checks are also enforced by the
        # download/freeze functions; four slots never become four independent people.
        by_donor = defaultdict(list)
        for row in values:
            by_donor[row['donor_id']].append(row)
        counts = defaultdict(lambda: {'donors': 0, 'query_units': 0, 'cells': 0})
        for donor, rows in by_donor.items():
            roles = {r['split'] for r in rows}
            if len(roles) != 1 or len(rows) != 4:
                raise ValueError('Every donor must retain one role and exactly four queries.')
            key = rows[0]['site'], rows[0]['split']
            counts[key]['donors'] += 1
            counts[key]['query_units'] += len(rows)
            counts[key]['cells'] += sum(int(r.get('n_cells', 0)) for r in rows)
        out = root / 'audit' / family
        write_records(out / 'site_role_counts.csv', [dict(family=family, site=k[0], role=k[1], **v)
                                                  for k, v in sorted(counts.items())])
        if family == 'GSFM':
            covariates = {person: dict(donor_id=person,
                numeric_covariates=dict(mean_sequence_length=mean(len(r['sequence']) for r in rows),
                    mean_GC_fraction=mean((r['sequence'].upper().count('G') + r['sequence'].upper().count('C')) / len(r['sequence']) for r in rows)),
                categorical_covariates=dict(population=rows[0].get('population', 'unknown')))
                for person, rows in by_donor.items()}
        else:
            covariates = {r['donor_id']: r for r in read_records(Path(paths['data_root']) / arm / 'actual_source_covariates.jsonl')}
        scores, protocol, estimator = metadata_only(values, covariates)
        marker = out / 'metadata/protocol.json'
        request = dict(manifest_sha256=digest(manifest), source_covariates=covariates)
        if not marker.exists():
            write_records(out / 'metadata/scores.csv', scores)
            write_records(out / 'metadata/metrics_CI.csv', evaluate_groups(scores, repeats=2000, seed=42))
            write_records(out / 'metadata/mixture_metrics_CI.csv', evaluate_groups(mixture_rows(scores), repeats=2000, seed=42))
            joblib.dump(estimator, out / 'metadata/attacker.joblib')
            save(marker, {**protocol, 'request': request, 'scores_sha256': digest(out / 'metadata/scores.csv')})
        else:
            old = json.loads(marker.read_text())
            if old['request'] != request or old['scores_sha256'] != digest(out / 'metadata/scores.csv'):
                raise ValueError('Metadata baseline/source binding changed.')
        report[family] = {**summary, 'manifest_sha256': digest(manifest),
                          'pretraining_candidate_exclusion_verified': False}
    if similarity and 'GSFM' in paths['arms']:
        output = root / 'audit/GSFM/similarity'
        if not (output / 'audit.json').exists():
            script('audit_gsfm.py', '--manifest', Path(paths['data_root']) / paths['arms']['GSFM'] / 'candidates.jsonl.gz',
                   '--vcf', Path(paths['data_root']) / 'gsfm/longer_input_audit/regional_32k.vcf.gz',
                   '--output', output)
    save(root / 'audit/SUMMARY.json', report)
    return report
