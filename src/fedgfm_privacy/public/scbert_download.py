"""Download the exact versioned scBERT mirror and register original gene assets."""
import io
import json
import tarfile
from pathlib import Path
import urllib.request

from .common import digest, load, save

COMMIT='262fd4b91f3f1c21a6e595d03d4ef423e16ffc99'
MIRROR_REVISION='cbf8b4eb68bb3a17dce9aad7250b5d027fe1f2b6'
WEIGHT_SHA='aa27109136580b24a1b985f63d0ba31f22490d09e71b13d1793cbff38619dfe3'


def download(root,assets_root):
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from fedgfm_privacy.core.scbert_assets import register
    root=Path(root);assets_root=Path(assets_root)
    target=root/'models/scbert/panglao_pretrain.pth';target.parent.mkdir(parents=True,exist_ok=True)
    source=Path(hf_hub_download('btraven/scbert-panglao-pretrain','panglao_pretrain.pth',revision=MIRROR_REVISION))
    if digest(source)!=WEIGHT_SHA:raise ValueError('Changed mirrored scBERT weights')
    if target.exists():
        if digest(target)!=WEIGHT_SHA:raise ValueError('Untracked scBERT weights')
    else:
        import shutil
        shutil.copyfile(source,target)
    work=root/'downloads/scbert';upstream=work/'upstream';upstream.mkdir(parents=True,exist_ok=True)
    url=f'https://api.github.com/repos/TencentAILabHealthcare/scBERT/tarball/{COMMIT}'
    archive=work/'upstream.tar.gz'
    if not archive.exists():urllib.request.urlretrieve(url,archive)
    with tarfile.open(archive) as handle:
        for item in handle.getmembers():
            if not item.isfile():continue
            parts=Path(item.name).parts[1:]
            if not parts or '..' in parts:raise ValueError('Unsafe upstream archive entry')
            if not (parts[0]=='performer_pytorch' or parts[-1] in ('LICENSE','utils.py')):continue
            out=upstream.joinpath(*parts);out.parent.mkdir(parents=True,exist_ok=True)
            out.write_bytes(handle.extractfile(item).read())
    order_url='https://raw.githubusercontent.com/btraven00/omni-scfm/c83bf9b82657a25d4d364edce9ab4ddbb2abfe72/modules/methods/scbert/panglao_human_genes.txt'
    order=work/'gene_order.json'
    if not order.exists():
        with urllib.request.urlopen(order_url) as response:names=response.read().decode().splitlines()
        save(order,names,frozen=True)
    names=load(order)
    if __import__('hashlib').sha256('\n'.join(names).encode()).hexdigest()!='4c09ba1912e184682fe5e7f32e2b443bdfb7883d0d0191551b38c6c2f155600f':
        raise ValueError('Gene order differs from recorded Panglao order')
    state=torch.load(target,map_location='cpu',weights_only=True);state=state.get('model_state_dict',state)
    matrix=state['pos_emb.emb.weight'].detach().cpu().float().numpy()
    if matrix.shape!=(16907,200) or not np.all(matrix[-1]==0):raise ValueError('Incorrect original gene2vec matrix')
    gene2vec=work/'gene2vec_16906.npy';np.save(gene2vec,matrix[:-1])
    if digest(gene2vec)!='fbf26c229cf7d6c01bc0449fde4b0bb85e558ae53c5ff19b27eaa9ae5447604d':
        raise ValueError('Reconstructed gene2vec differs from reference asset')
    args=work/'args.json';save(args,dict(dim=200,depth=6,heads=10,local_attn_heads=0,gene_num=16906,bin_num=5),frozen=True)
    provenance=work/'provenance.json'
    save(provenance,dict(checkpoint_source=f'https://huggingface.co/btraven/scbert-panglao-pretrain/resolve/{MIRROR_REVISION}/panglao_pretrain.pth',
        checkpoint_sha256=WEIGHT_SHA,gene_order_source=order_url,
        gene2vec_source='Reconstructed from the pinned mirror positional embedding, excluding final zero row',
        upstream_commit=COMMIT,official_checkpoint_byte_identity_independently_certified=False,
        OneK1K_overlap_status='unresolved'),frozen=True)
    register(assets_root,upstream_repo=upstream,gene_order=order,gene2vec=gene2vec,args=args,provenance=provenance)
