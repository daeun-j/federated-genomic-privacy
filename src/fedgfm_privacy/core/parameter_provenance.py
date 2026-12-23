"""Record candidate origins, frozen policies, and selection implementations."""
from pathlib import Path
import json
from ..defenses import targeted_defense_defaults
from ..manuscript_defenses import MANUSCRIPT_SOURCE
from .io import write_json,write_records,sha256


def export(output,*,search_policy=None,dp_search_policy=None,model_search_policy=None):
    output=Path(output);rows=[]
    implementation_choices={'eta','eps','svd_rtol'}
    for defense in ('leakage_filter','advsmooth'):
        for name,value in targeted_defense_defaults(defense).items():
            rows.append({'defense':defense,'parameter':name,'value_json':json.dumps(value),
                'selection_protocol':'fixed_before_new_target_results_no_search',
                'origin':'explicit_implementation_choice_not_specified_in_manuscript'
                    if defense=='leakage_filter' and name in implementation_choices else 'manuscript_implementation_default',
                'historical_tuning_dataset':'not_verified_do_not_claim_no_historical_tuning',
                'tuning_dataset':'none_fixed_not_data_selected',
                'search_grid':'none','target_privacy_used':False,'fixed_as_of':'2026-10-28'})
    source=Path(__file__).parents[1]
    if search_policy is not None:
        for row in rows:
            row.update(selection_protocol='anchor_only_auxiliary_search_required_before_target',
                tuning_dataset='shadow_donors_and_independent_utility_fit_validation_only',
                search_grid='provenance/defense_search_policy.json; selected values in tuning/*/*/selected_parameters.csv',
                value_is_final_selected_setting=False)
        policy_path=output/'defense_search_policy.json'
        if policy_path.exists() and json.loads(policy_path.read_text())!=search_policy:
            raise ValueError('Frozen defense search policy changed; choose a new work root')
        write_json(policy_path,search_policy)
    report={'parameters':rows,'manuscript_source':MANUSCRIPT_SOURCE,
        'implementation_sha256':{name:sha256(source/name) for name in ('defenses.py','manuscript_defenses.py')},
        'startup':'LF projection after five complete past raw updates; current update excluded',
        'vector_order':'sorted floating-point parameter names; CPU flattening',
        'numerical_rank':'machine_epsilon*min(d,history_window) unless svd_rtol fixed',
        'historical_tuning_claim_verified':False,'new_target_privacy_used_for_selection':False}
    if search_policy is not None:
        report.update(search_required=True,search_policy_sha256=sha256(policy_path),
            selection_implementation_sha256=sha256(Path(__file__).with_name('defense_tuning.py')),
            startup='LF projection after the selected history_window complete past raw updates; current update excluded',
            final_values_source='tuning/<backbone>/<training_protocol>/SELECTION.json')
    if dp_search_policy is not None:
        policy_path=output/'dp_search_policy.json'
        if policy_path.exists() and json.loads(policy_path.read_text())!=dp_search_policy:
            raise ValueError('Frozen DP search policy changed; use a new work root')
        write_json(policy_path,dp_search_policy)
        report.update(dp_search_required=True,dp_search_policy_sha256=sha256(policy_path),
            dp_selection_implementation_sha256=sha256(Path(__file__).with_name('dp_tuning.py')),
            DP_parameters_source='dp_tuning/<backbone>/donor_matched/SELECTION.json',
            DP_budget_scope='one trained global trajectory; joint publication requires composition')
    if model_search_policy is not None:
        policy_path=output/'model_search_policy.json'
        if policy_path.exists() and json.loads(policy_path.read_text())!=model_search_policy:
            raise ValueError('Frozen model LR policy changed; choose a new work root')
        write_json(policy_path,model_search_policy)
        report.update(model_search_required=True,model_search_policy_sha256=sha256(policy_path),
            model_selection_implementation_sha256=sha256(Path(__file__).with_name('model_tuning.py')),
            model_learning_rates_source='model_tuning/<backbone>/<protocol>/SELECTION.json')
    path=output/'defense_parameter_provenance.json'
    if path.exists() and json.loads(path.read_text())!=report:
        raise ValueError('Frozen defense settings/provenance changed; use a new experiment root')
    write_json(path,report);write_records(output/'defense_parameter_provenance.csv',rows)
    return report
