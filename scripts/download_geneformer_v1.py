#!/usr/bin/env python3
"""Download the pinned original6L/12L masked-LM checkpoints, never the V2 root."""
import argparse
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fedgfm_privacy.core.donor_native_inputs import GENEFORMER_REVISION, GENEFORMER_V1_12L_REVISION
from fedgfm_privacy.core.io import sha256,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--models',nargs='+',choices=['geneformer-v1-10m','geneformer-v1-12l'],
        default=['geneformer-v1-10m','geneformer-v1-12l'])
    args=parser.parse_args()
    from huggingface_hub import HfApi,hf_hub_download
    for directory,revision,folder in (
        ('Geneformer-V1-10M',GENEFORMER_REVISION,'Geneformer-V1-10M'),
        ('Geneformer-V1-12L',GENEFORMER_V1_12L_REVISION,'gf-12L-30M-i2048')):
        if ('geneformer-v1-10m' if directory=='Geneformer-V1-10M' else 'geneformer-v1-12l') not in args.models:
            continue
        available=HfApi().list_repo_files('ctheodoris/Geneformer',revision=revision)
        weights=next((name for name in ('model.safetensors','pytorch_model.bin') if folder+'/'+name in available),None)
        if weights is None:raise ValueError('Original masked-LM weights missing; no random/task-head fallback')
        target=args.output/directory;target.mkdir(parents=True,exist_ok=True);files={}
        for name in ('config.json',weights):
            source=Path(hf_hub_download('ctheodoris/Geneformer',folder+'/'+name,revision=revision))
            destination=target/name
            if destination.exists() and sha256(destination)!=sha256(source):
                raise ValueError('Existing local checkpoint differs; use a new output directory')
            if not destination.exists():shutil.copyfile(source,destination)
            files[name]=sha256(destination)
        expected=6 if directory.endswith('10M') else 12
        if json.loads((target/'config.json').read_text())['num_hidden_layers']!=expected:
            raise ValueError('Downloaded checkpoint depth mismatch')
        write_json(target/'download_provenance.json',{'repository':'ctheodoris/Geneformer',
            'revision':revision,'subfolder':folder,'files':files,'source_donor_exclusion_certified':False})
        print(target,flush=True)


if __name__=='__main__':main()
