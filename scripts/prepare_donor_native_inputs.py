#!/usr/bin/env python3
"""Fetch small official tokenizer assets, then freeze per-cell native inputs.

The assets command never downloads model weights. Export uses the same raw
cells for every checkpoint, with token IDs and query randomness fixed before
membership scores are observed.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
import urllib.request

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / 'src'))
from fedgfm_privacy.core.donor_native_inputs import GENEFORMER_REVISION, GENEFORMER_V1_12L_REVISION, PRIMARY_MODEL_NAMES, atomic_json, digest

DRIVE_FOLDER = '1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y'


def fetch_small(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = path.with_name(path.name + '.source.json')
    if path.exists():
        saved = json.loads(marker.read_text()) if marker.exists() else {}
        if saved.get('url') != url or saved.get('sha256') != digest(path):
            raise ValueError('Existing asset differs from tracked origin: ' + str(path))
        return saved
    request = urllib.request.Request(url, headers={'User-Agent': 'Codex-public-data-inspection/1.0'})
    part = path.with_name(path.name + '.part')
    with urllib.request.urlopen(request, timeout=40) as source, part.open('wb') as target:
        total = 0
        for block in iter(lambda: source.read(1024 * 1024), b''):
            total += len(block)
            if total > 25 * 1024 * 1024:
                raise ValueError('Tokenizer-only download exceeded 25 MiB; no weights accepted')
            target.write(block)
        resolved = source.url
    part.replace(path)
    saved = {'url': url, 'resolved_url': resolved, 'sha256': digest(path), 'bytes': path.stat().st_size,
             'publisher_checksum_verified': False, 'model_weights_downloaded': False}
    atomic_json(marker, saved)
    print('[asset]', path.name, saved['bytes'], flush=True)
    return saved


class DriveLinks(HTMLParser):
    def __init__(self):
        super().__init__(); self.current = None; self.text = []; self.files = {}
    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            href = dict(attrs).get('href', '')
            match = re.match(r'https://drive\.google\.com/file/d/([-\w]{25,})/view', href)
            if match: self.current, self.text = match[1], []
    def handle_data(self, data):
        if self.current: self.text.append(data)
    def handle_endtag(self, tag):
        if tag == 'a' and self.current:
            self.files[''.join(self.text).strip()] = self.current
            self.current = None


def assets(root, models=PRIMARY_MODEL_NAMES):
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    jobs = {}
    base = f'https://huggingface.co/ctheodoris/Geneformer/resolve/{GENEFORMER_REVISION}/'
    for version, directory, suffix in [('v1', 'geneformer/gene_dictionaries_30m', 'gc30M'),
                                       ('v2', 'geneformer', 'gc104M')]:
        if not any(name.startswith('geneformer-'+version) for name in models):continue
        for stem in ('token_dictionary', 'gene_median_dictionary', 'ensembl_mapping_dict'):
            name = f'{stem}_{suffix}.pkl'
            jobs[f'geneformer/{version}/{name}'] = base + directory + '/' + name
    for checkpoint in ('Geneformer-V1-10M', 'Geneformer-V2-104M', 'Geneformer-V2-316M'):
        if checkpoint.lower() in models:
            jobs[f'geneformer/{checkpoint}/config.json'] = base + checkpoint + '/config.json'
    if 'geneformer-v1-12l' in models:
        jobs['geneformer/gf-12L-30M-i2048/config.json'] = (f'https://huggingface.co/ctheodoris/Geneformer/resolve/'
            f'{GENEFORMER_V1_12L_REVISION}/gf-12L-30M-i2048/config.json')
    jobs['source/geneformer_tokenizer.py'] = base + 'geneformer/tokenizer.py'
    jobs['source/geneformer_init.py'] = base + 'geneformer/__init__.py'
    scgpt_commit = None
    try:
        if 'scgpt' not in models:raise StopIteration
        meta = fetch_small('https://api.github.com/repos/bowang-lab/scGPT/commits/main', root/'source/scgpt_revision.json')
        scgpt_commit = json.loads((root/'source/scgpt_revision.json').read_text())['sha']
    except StopIteration:
        pass
    except Exception as error:
        print('[asset metadata unavailable] scGPT commit:', str(error), flush=True)
    ref = scgpt_commit or 'main'
    for name, upstream in [('scgpt_preprocess.py','scgpt/preprocess.py'),
                            ('scgpt_gene_tokenizer.py','scgpt/tokenizer/gene_tokenizer.py'),
                            ('scgpt_readme.md','README.md')]:
        if 'scgpt' in models:
            jobs['source/'+name] = f'https://raw.githubusercontent.com/bowang-lab/scGPT/{ref}/{upstream}'
    results, failures = {}, {}
    def one(item):
        name, url = item
        try: return name, fetch_small(url, root/name), None
        except Exception as error: return name, None, type(error).__name__ + ': ' + str(error)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for name, saved, error in pool.map(one, jobs.items()):
            if error: failures[name] = error
            else: results[name] = saved
    try:
        if 'scgpt' not in models:raise StopIteration
        listing = root/'source/scgpt_official_folder.html'
        listing_url = f'https://drive.google.com/embeddedfolderview?id={DRIVE_FOLDER}'
        fetch_small(listing_url, listing)
        parser = DriveLinks(); parser.feed(listing.read_text())
        atomic_json(root/'source/scgpt_official_file_ids.json', parser.files)
        for name in ('vocab.json','args.json'):
            if name not in parser.files:
                raise ValueError('Official folder listing did not expose exactly named ' + name)
            url = 'https://drive.google.com/uc?export=download&id=' + parser.files[name]
            saved = fetch_small(url, root/'scgpt'/name)
            if not isinstance(json.loads((root/'scgpt'/name).read_text()), dict):
                raise ValueError('Official small asset is not a JSON dictionary')
            results['scgpt/'+name] = saved
    except StopIteration:
        pass
    except Exception as error:
        failures['scgpt_official_drive'] = type(error).__name__ + ': ' + str(error)
    summary = {'geneformer_revision': GENEFORMER_REVISION, 'scgpt_revision': scgpt_commit,
               'model_weights_downloaded': False, 'files': results, 'failures': failures,
               'scgpt_official_folder': 'https://drive.google.com/drive/folders/'+DRIVE_FOLDER,
               'status': 'small_assets_complete' if not failures else 'small_assets_partial_no_fallback_mirror'}
    # A failed first attempt can be resumed; the detailed file origins stay immutable.
    target = root/'asset_manifest.json'
    if target.exists():
        previous=json.loads(target.read_text())
        summary={**previous,**summary,'files':{**previous.get('files',{}),**results}}
    atomic_json(target, summary)
    print(json.dumps({'status': summary['status'], 'files':len(results),'failures':failures},indent=2),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('assets');p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--models',nargs='+',default=list(PRIMARY_MODEL_NAMES))
    p=sub.add_parser('register-scbert');p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--upstream-repo',type=Path,required=True)
    p.add_argument('--gene-order',type=Path,required=True);p.add_argument('--gene2vec',type=Path,required=True)
    p.add_argument('--args',type=Path,required=True);p.add_argument('--provenance',type=Path,required=True)
    p=sub.add_parser('export');p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--models',nargs='+',default=list(PRIMARY_MODEL_NAMES))
    p.add_argument('--query-seed',type=int,default=1729)
    args=parser.parse_args()
    if args.command=='assets': assets(args.assets,args.models)
    elif args.command=='register-scbert':
        from fedgfm_privacy.core.scbert_assets import register
        register(args.assets,upstream_repo=args.upstream_repo,gene_order=args.gene_order,
            gene2vec=args.gene2vec,args=args.args,provenance=args.provenance)
    else:
        from fedgfm_privacy.core.donor_native_inputs import export_views
        export_views(args.manifest,args.assets,args.output,models=args.models,query_seed=args.query_seed)


if __name__=='__main__': main()
