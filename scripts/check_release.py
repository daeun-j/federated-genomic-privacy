#!/usr/bin/env python3
"""Check source syntax, public catalog and absence of private/binary run artifacts."""
import ast
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    issues = []
    ignored = {'__pycache__', '.git', '.venv', 'venv', '.pytest_cache', 'build', 'dist'}
    forbidden = ('.pt', '.pth', '.safetensors', '.h5ad', '.vcf', '.vcf.gz', '.fa', '.fa.gz', '.pkl', '.npy', '.npz', '.joblib')
    count = 0
    for path in ROOT.rglob('*'):
        relative = path.relative_to(ROOT)
        if not path.is_file() or set(relative.parts) & ignored:
            continue
        if path.name.endswith(forbidden):
            issues.append('Unreviewed data/weight artifact: ' + str(relative))
        if path.suffix == '.py':
            try:
                ast.parse(path.read_text(), filename=str(relative))
            except SyntaxError as error:
                issues.append(str(error))
            count += 1
        if path.name.startswith('.env') and not path.name.endswith('.example'):
            issues.append('Environment/secret file: ' + str(relative))
    catalog = json.loads((ROOT / 'configs/models.json').read_text())
    excluded = {'scgpt', 'geneformer-v2-104m', 'geneformer-v2-316m'}
    if len(catalog) != 8 or set(catalog) & excluded:
        issues.append('Public catalog must contain only the eight included models.')
    for path in (ROOT / 'results/reference').rglob('*.csv'):
        with path.open(newline='') as stream:
            header = next(csv.reader(stream), [])
        if {'donor_id', 'candidate_id', 'member', 'h5ad_path'} & set(header):
            issues.append('Individual record in aggregate reference folder: ' + str(path.relative_to(ROOT)))
    required = ['README.md', 'LICENSE', 'CITATION.cff', 'THIRD_PARTY.md',
                'docs/REQUIREMENTS.md', 'docs/PROTOCOL.md', 'docs/MODELS.md',
                'docs/RECOVERY.md', 'docs/VALIDATION.md', 'scripts/fedgfm.py']
    for name in required:
        if not (ROOT / name).is_file():
            issues.append('Missing release document/entry point: ' + name)
    if issues:
        print('\n'.join(issues), file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(dict(status='source_release_checks_passed', python_files=count,
                         public_models=len(catalog), data_or_training_completed_claimed=False), indent=2))


if __name__ == '__main__':
    main()
