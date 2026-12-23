"""Internal process entry for hash-bound auxiliary training jobs."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    train=sub.add_parser('train');train.add_argument('--config',required=True)
    train.add_argument('--cohort',choices=['target','shadow'],default='target')
    train.add_argument('--output')
    args=p.parse_args(argv);config=json.loads(Path(args.config).read_text())
    if args.output:config['output']=args.output
    from .training import run_training
    try:run_training(config,cohort=args.cohort)
    except FloatingPointError as error:
        if config.get('model_tuning_trial'):
            from .model_tuning import record_numerical_failure
            record_numerical_failure(config,str(error))
        elif config.get('dp_tuning_trial'):
            from .dp_tuning import record_numerical_failure
            record_numerical_failure(config,str(error))
        raise


if __name__=='__main__':main()
