#!/usr/bin/env python3
"""Explicit global-release boundary and independent GD+RA scoring."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fedgfm_privacy.core.external_observer import publish,score,prepare_queries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='stage',required=True)
    p=sub.add_parser('publish');p.add_argument('--run',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('queries');p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('score');p.add_argument('--bundle',required=True);p.add_argument('--queries',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--native-summary')
    args=parser.parse_args()
    if args.stage=='publish':publish(args.run,args.output)
    elif args.stage=='queries':prepare_queries(args.manifest,args.output)
    else:score(args.bundle,args.queries,args.output,device=args.device,native_summary=args.native_summary)


if __name__=='__main__':main()
