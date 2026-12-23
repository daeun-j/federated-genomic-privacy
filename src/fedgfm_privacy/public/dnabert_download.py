import json,hashlib,shutil
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download,snapshot_download

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def download(root):
    root=Path(root);output=root/'models/dnabert2';marker=root/'MODEL_DOWNLOAD.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        for name,digest in saved['files'].items():
            if sha(output/name)!=digest:raise ValueError('Checkpoint changed: '+name)
        return output
    api=HfApi();repo='zhihan1996/DNABERT-2-117M';fork='quietflamingo/dnabert2-no-flashattention'
    pin=root/'MODEL_REVISIONS.json'
    if pin.exists():revs=json.loads(pin.read_text())
    else:
        revs={'official':'7bce263b15377fc15361f52cfab88f8b586abda0','no_flash_code':'813031b2bf86d9e960a027e2734c908009f31601'}
        pin.write_text(json.dumps(revs,indent=2)+'\n')
    official=root/'downloads/official';implementation=root/'downloads/no_flash'
    snapshot_download(repo,revision=revs['official'],local_dir=str(official),
        allow_patterns=['config.json','tokenizer*','special_tokens_map.json','vocab*','merges*'])
    filenames={f.rfilename for f in api.model_info(repo,revision=revs['official']).siblings}
    weight='model.safetensors' if 'model.safetensors' in filenames else 'pytorch_model.bin'
    if weight not in filenames:raise ValueError('Unsupported official checkpoint layout')
    hf_hub_download(repo,weight,revision=revs['official'],local_dir=str(official))
    snapshot_download(fork,revision=revs['no_flash_code'],local_dir=str(implementation),allow_patterns=['*.py','config.json'])
    a=json.loads((official/'config.json').read_text());b=json.loads((implementation/'config.json').read_text())
    fields=['hidden_size','num_attention_heads','num_hidden_layers','intermediate_size','vocab_size','hidden_dropout_prob','attention_probs_dropout_prob','layer_norm_eps','hidden_act','max_position_embeddings','type_vocab_size','alibi_starting_size']
    if any(a.get(k)!=b.get(k) for k in fields):raise ValueError('No-flash implementation architecture differs from original')
    # Pin the no-FlashAttention implementation by hash; a changed file must be reviewed before use.
    expected='ace7806671a3e8d130813d7b17e168d7f9f5dd0894443bfa1ee2d2e88cbc5e71'
    if sha(implementation/'bert_layers.py')!=expected:raise ValueError('No-flash implementation changed; original data untouched')
    output.mkdir(parents=True,exist_ok=True)
    for f in official.iterdir():
        if f.is_file():shutil.copy2(f,output/f.name)
    for f in implementation.glob('*.py'):shutil.copy2(f,output/f.name)
    # Use the implementation's config (auto_map); the architecture fields were checked above.
    shutil.copy2(implementation/'config.json',output/'config.json')
    saved={'official_repo':repo,'implementation_repo':fork,'revisions':revs,
      'original_weight_sha256':sha(official/weight),'weight_file':weight,
      'files':{f.name:sha(f) for f in sorted(output.iterdir()) if f.is_file()},
      'original_weights_and_tokenizer':True,'attention_implementation':'reviewed no-flash fork',
      'numerical_identity_to_original_flash_kernel_claimed':False}
    marker.write_text(json.dumps(saved,indent=2)+'\n');return output
