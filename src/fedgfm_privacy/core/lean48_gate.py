"""Separate amended protocol. Legacy ordered selections continue to use their original gates."""
import json
from pathlib import Path
from .io import sha256

def require_lean_config(config):
    path=Path(config['lean48_job'])
    spec=json.loads(path.read_text())
    if spec!=config or path.resolve().parent != Path(config['lean48_contract']).resolve().parent/'jobs':
        raise ValueError('Lean job differs from its frozen configuration')
    if sha256(config['lean48_contract'])!=config['lean48_contract_sha256']:
        raise ValueError('Protocol changed after job freeze')
    contract=json.loads(Path(config['lean48_contract']).read_text())
    family=config['backbone']
    branch=config['training_protocol']
    selected=contract['models'][family]['branches'][branch]
    if config['learning_rate']!=selected['lr'] or config['expected_model_selection_sha256']!=selected['selection_sha256']:
        raise ValueError('Learning rate differs from the original screened/refit winner')
    if config['seed']==5101:
        if config['cohort']!='shadow':raise ValueError('Development is shadow-only')
    elif config['seed'] not in contract['final_seeds']:
        raise ValueError('Undeclared final seed')
    if config.get('lean48_selection'):
        if sha256(config['lean48_selection'])!=config['lean48_selection_sha256']:
            raise ValueError('Final config uses changed development selection')
    elif config['seed']!=5101:raise ValueError('Missing frozen pre-target selection')
