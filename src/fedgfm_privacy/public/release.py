"""Local release exports and conservative retirement of completed LR checkpoints."""
from pathlib import Path
import json
import os
import shutil
import time

from .common import REPOSITORY, digest, load, save
from fedgfm_privacy.core.io import read_records, write_records


def export(root, settings, paths, output, *, include_individual=False):
    """Assemble local artifacts without claiming a GitHub/Zenodo publication."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a fresh release directory.')
    source = root / 'results'
    complete = load(source / 'COMPLETE.json')
    for name, expected in complete['outputs'].items():
        if digest(source / name) != expected:
            raise ValueError('Reported numerical output changed before export.')
    output.mkdir(parents=True)
    copied = []
    for filename in source.rglob('*.csv'):
        # Aggregates include estimates, intervals and realized operating points;
        # individual donor scores/attacker fits are opt-in local exports.
        if not include_individual and (filename.name in {'raw_target_scores.csv', 'adaptive_scores.csv', 'round_adaptive_scores.csv', 'run_evidence_registry.csv'}
                                      or 'conditions' in filename.relative_to(source).parts):
            continue
        target = output / 'results' / filename.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(filename, target)
        copied.append(str(target.relative_to(output)))
    for name in ('experiment.json', 'CONTRACT.json', 'DEFENSE_SELECTION.json', 'FINAL_PLAN.json'):
        # Frozen inputs keep their original local paths: rewriting them would
        # invalidate their recorded hashes.
        target = output / 'provenance' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    if include_individual:
        for family, arm in paths['arms'].items():
            manifest = Path(paths['data_root']) / arm / 'candidates.jsonl.gz'
            people = {r['donor_id']: dict(donor_id=r['donor_id'], family=family, site=r['site'], role=r['split'])
                      for r in read_records(manifest)}
            write_records(output / 'assignments' / (family + '_donor_roles.csv'), list(people.values()))
        # Raw sequences/counts, genotypes, h5ad files, private model states and
        # noise seeds are never copied by this exporter.
    save(output / 'RELEASE_MANIFEST.json', dict(schema='fedgfm-local-release-candidate-v1',
        individual_records_included=include_individual, internet_publication_performed=False,
        new_zenodo_DOI=None, source_terms_and_consent_review_required_before_publication=True,
        biological_sources_redistributed=False, private_training_checkpoints_redistributed=False,
        files={str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}))
    print('LOCAL_RELEASE_CANDIDATE', output)


def prune_lr(root, settings, paths, *, apply=False):
    """Delete only retired LR trials after selection and real utility verification.

    Final, development, native pretrained and observer weights are excluded.
    An explicit --apply is required. The CLI workspace lock prevents another
    public controller from training this same workspace during the operation.
    """
    from fedgfm_privacy.core.model_tuning import require_selection, selection_path
    from .experiments import base_config, BRANCHES
    files = []
    for model in settings['models']:
        for branch in ('site_fedavg',):
            base = base_config(paths, model, branch)
            if not selection_path(base,branch).exists():continue
            require_selection(base, branch)
            selected = selection_path(base, branch)
            for stage in ('screen', 'refit'):
                for assessment, expected in load(selected.parent / (stage + '_SUMMARY.json'))['assessment_sha256'].items():
                    if digest(assessment) != expected:
                        raise ValueError('Changed LR assessment evidence.')
                    record = load(assessment)
                    run = Path(assessment).parent.parent
                    if not list(run.glob('*.pt')):
                        continue
                    if (record['cohort'] != 'shadow' or record['target_results_test_utility_or_attack_metrics_used'] is not False
                            or load(run / 'completion.json').get('status') != 'complete'):
                        raise ValueError('Only completed shadow LR trials may be retired.')
                    for filename, expected in record['artifact_sha256'].items():
                        if digest(filename) != expected:
                            raise ValueError('LR utility artifacts changed.')
                    config = load(run / 'run_config.json')
                    endpoint = run / f'checkpoint_{config["rounds"]:04d}.pt'
                    if digest(endpoint) != record['inputs']['checkpoint_sha256']:
                        raise ValueError('LR endpoint no longer matches its utility assessment.')
                    for filename in sorted(run.glob('*.pt')):
                        if filename.is_symlink() or not filename.resolve().is_relative_to(root.resolve()):
                            raise ValueError('Checkpoint path escapes the selected workspace.')
                        files.append(dict(path=str(filename), bytes=filename.stat().st_size,
                            sha256=digest(filename), assessment=assessment, assessment_sha256=digest(assessment),
                            selection=str(selected), selection_sha256=digest(selected)))
    destination = root / 'storage_cleanup' / str(time.time_ns())
    save(destination / 'PLAN.json', dict(files=files, bytes=sum(r['bytes'] for r in files),
        scope='completed_selected_shadow_LR_only', final_and_pretrained_checkpoints_excluded=True,
        weight_replay_after_deletion=False, apply_requested=apply))
    if apply:
        # Revalidate the full inventory before deleting the first file.
        for row in files:
            if (digest(row['path']) != row['sha256'] or digest(row['assessment']) != row['assessment_sha256']
                    or digest(row['selection']) != row['selection_sha256']):
                raise ValueError('Cleanup input changed after planning.')
        with (destination / 'DELETIONS.jsonl').open('x') as journal:
            for row in files:
                Path(row['path']).unlink()
                journal.write(json.dumps({**row, 'deleted_unix': time.time()}) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
    save(destination / 'RESULT.json', dict(files=len(files), logical_bytes=sum(r['bytes'] for r in files), applied=apply))
    print('LR_CHECKPOINT_CLEANUP', destination, 'apply', apply, 'files', len(files))
