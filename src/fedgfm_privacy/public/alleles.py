"""Matched original/fine-tuned sequence controls and membership-stratified phase effects."""
from collections import defaultdict
from pathlib import Path

from .common import REPOSITORY, digest, load, save
from fedgfm_privacy.core.io import read_records, write_records


def _verify_phase(folder):
    request = load(folder / 'REQUEST.json')
    for filename, expected in request['checkpoint_files'].items():
        if digest(filename) != expected:
            raise ValueError('Cached allele input changed: ' + filename)
    for row in read_records(folder / 'registry.csv'):
        directory = Path(row['path'])
        for name, expected in load(directory / 'STATUS.json')['output_sha256'].items():
            if digest(directory / name) != expected:
                raise ValueError('Cached allele output changed: ' + name)


def _effects(folder):
    originals = read_records(folder / 'all_original_RA_scores.csv')
    lookup = {}
    for row in originals:
        key = row['backbone'], row['defense'], row['seed'], row['candidate_id']
        if key in lookup:
            raise ValueError('Ambiguous original query/defense/seed in allele controls.')
        lookup[key] = row
    effects = []
    for row in read_records(folder / 'all_control_RA_scores.csv'):
        original = lookup[row['backbone'], row['defense'], row['seed'], row['paired_candidate_id']]
        key = row['backbone'], row['seed'], row['paired_candidate_id'], row['control'], row.get('replacement_donor_id', '')
        effects.append((key, float(row['score']) - float(original['score']), int(original['member']), row))
    return effects


def phase_contrasts(pretrained, finetuned, output, *, repeats=2000):
    """Pair the same query/replacement across phases; never subtract unmatched summary means."""
    import numpy as np
    from fedgfm_privacy.core.statistics import resample_clusters
    before = {}
    for key, effect, member, row in _effects(pretrained):
        if key in before:
            raise ValueError('Original phase contains duplicate query/control pairs.')
        before[key] = effect, member
    by_donor, missing = defaultdict(list), []
    for key, after, member, row in _effects(finetuned):
        if key not in before:
            missing.append(dict(backbone=row['backbone'], defense=row['defense'], key=list(key),
                                reason='query_replacement_pair_not_available_in_both_phases'))
            continue
        pre, original_member = before[key]
        if member != original_member:
            raise ValueError('Membership role changed across sequence-control phases.')
        group = row['backbone'], row['defense'], row['site'], row['control'], row['seed'], row['donor_id'], member
        by_donor[group].append((pre, after))
    groups = defaultdict(list)
    for (model, defense, site, control, seed, donor, member), values in by_donor.items():
        average = np.asarray(values).mean(axis=0)
        groups[model, defense, site, control].append(dict(family='GSFM', site=site, seed=seed,
            donor_id=donor, member=member, pre=float(average[0]), post=float(average[1])))
    def statistic(data):
        per_seed = []
        for seed in sorted({r['seed'] for r in data}):
            members = [r for r in data if r['seed'] == seed and r['member'] == 1]
            nonmembers = [r for r in data if r['seed'] == seed and r['member'] == 0]
            if not members or not nonmembers:
                raise ValueError('A paired allele contrast requires both donor roles within each seed.')
            delta = np.mean([[r['pre'], r['post']] for r in members], axis=0) - np.mean([[r['pre'], r['post']] for r in nonmembers], axis=0)
            per_seed.append([delta[0], delta[1], delta[1] - delta[0]])
        return np.mean(per_seed, axis=0)
    rows = []
    for key, data in groups.items():
        try:
            point = statistic(data)
        except ValueError as error:
            missing.append(dict(backbone=key[0], defense=key[1], site=key[2], control=key[3], reason=str(error)))
            continue
        rng = np.random.default_rng(1729)
        draws = np.asarray([statistic(resample_clusters(data, rng)) for _ in range(repeats)])
        bounds = np.quantile(draws, [.025, .975], axis=0)
        for i, contrast in enumerate(('pre_member_minus_nonmember', 'post_member_minus_nonmember', 'post_minus_pre_member_nonmember_contrast')):
            rows.append(dict(backbone=key[0], defense=key[1], site=key[2], control=key[3], contrast=contrast,
                estimate=float(point[i]), ci_low=float(bounds[0, i]), ci_high=float(bounds[1, i]),
                n_donors=len({r['donor_id'] for r in data}), n_seeds=len({r['seed'] for r in data}),
                uncertainty='crossed_seed_donor_stratified_by_membership',
                interpretation='paired_score_effect_not_genetic_causation'))
    write_records(output / 'allele_member_nonmember_contrast_CI.csv', rows)
    save(output / 'unpaired_or_unestimable.json', missing)
    save(output / 'COMPLETE.json', dict(status='available_paired_phase_contrasts_analyzed',
         unavailable_pairs_or_contrasts=len(missing), no_new_membership_truth=True, bootstrap_repeats=repeats))


def run(root, settings, paths, *, phase):
    from fedgfm_privacy.core.conditional_controls import run_allele_controls
    catalog = load(REPOSITORY / 'configs/models.json')
    models = [m for m in settings['models'] if catalog[m]['family'] == 'GSFM']
    if not models:
        raise ValueError('Optional sequence substitution controls require a GSFM workspace.')
    for current in ('pretrained', 'finetuned') if phase == 'both' else (phase,):
        folder = root / 'alleles' / current
        if (folder / 'STATUS.json').exists():
            _verify_phase(folder)
            continue
        if folder.exists():
            raise FileExistsError('Partial allele analysis is preserved; use a fresh output after inspecting it.')
        run_allele_controls(paths, phase=current, kind='both', models=models,
                           plan_root=root / 'plan', output=folder, seeds=settings['protocol']['final_seeds'])
        _verify_phase(folder)
    if phase == 'both':
        phase_contrasts(root / 'alleles/pretrained', root / 'alleles/finetuned', root / 'alleles/phase_contrasts')
