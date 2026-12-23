"""Execute real local-update and native-head defense paths on a tiny embedding model."""
from pathlib import Path
import json
import pytest
from fedgfm_privacy.public.common import load,REPOSITORY
from fedgfm_privacy.core.io import write_records
from fedgfm_privacy.core.data import assign_donor_splits
from fedgfm_privacy.core.training import run_training

@pytest.mark.parametrize('defense',['none','leakage_filter','advsmooth','donor_cdp','donor_ldp','ldp_fed','nbafl','fedsel','relax_loss','soteria'])
def test_native_training_defense_paths(tmp_path,defense):
    rows=[dict(candidate_id=f'd{i}:q{q}',donor_id=f'd{i}',site=str(i%2),family='GSFM',features=[i,1,2],label=i%2)
          for i in range(20) for q in range(4)]
    rows=assign_donor_splits(rows,seed=42,fractions=(.2,.2,.2,.2,.2))
    manifest=tmp_path/'queries.jsonl';write_records(manifest,rows)
    roster=tmp_path/'roster.jsonl';write_records(roster,[dict(donor_id=f'd{i}',site=str(i%2)) for i in range(20)])
    reference=load(REPOSITORY/'configs/reproduction.json')['models']['dnabert2']
    parameters=reference['adapted_defenses'].get(defense,reference['defenses'].get(defense,{}))
    config=dict(adapter='fixture_native_adapter:FixtureAdapter',backbone='synthetic_embedding_fixture',
        manifest=str(manifest),query_manifest=str(manifest),output=str(tmp_path/'run'),device='cpu',
        seed=42,rounds=2,evaluate_rounds=[2],local_epochs=1,batch_size=4,learning_rate=.001,
        local_training_unit='donor',training_protocol='donor_matched',public_normalizer=32,
        defense=defense,defense_kwargs=parameters,save_client_uploads=False,
        dp=dict(epsilon=4.,delta=1e-5,clip_norm=.01,public_normalizer=32,public_roster=str(roster),adjacency='add_remove'))
    run_training(config,cohort='target')
    completed=json.loads((tmp_path/'run/completion.json').read_text());assert completed['status']=='complete'
    if defense in ('ldp_fed','nbafl'):
        ledger=json.loads((tmp_path/'run/privacy_ledger.json').read_text())
        assert ledger and ledger[-1]['privacy_unit']=='site_local_dataset'
    if defense=='soteria':
        diagnostics=[json.loads(line) for line in (tmp_path/'run/defense_diagnostics.jsonl').read_text().splitlines()]
        assert len(diagnostics)==2
        assert all(d['head']=='lm_head' and d['features']==4 and d['pruned_features']==3 for d in diagnostics)
