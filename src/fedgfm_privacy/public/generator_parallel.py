"""Explicit autograd-preserving layer placement, no inference offload."""
import json,os,types
import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from fedgfm_privacy.core import adapters

def layer_device(index,count,devices=4):
    if devices not in (2,4):raise ValueError('Only two or four GPUs are supported')
    if count<devices or not 0<=index<count:raise ValueError('Invalid decoder layer count/index')
    return min(devices-1,index*devices//count)
def transfer(value,device):
    if isinstance(value,torch.Tensor):return value.to(device)
    if isinstance(value,tuple):return tuple(transfer(x,device) for x in value)
    if isinstance(value,list):return [transfer(x,device) for x in value]
    if isinstance(value,dict):return {k:transfer(v,device) for k,v in value.items()}
    return value
def place(module,index):
    device=torch.device('cuda',index)
    module.to(device)
    def move(module,args,kwargs):return transfer(args,device),transfer(kwargs,device)
    module.register_forward_pre_hook(move,with_kwargs=True)

def checkpoint_layer(module):
    # Native preflight uses eval()+backward. Transformers' built-in training-only
    # checkpoint flag does not bound that graph, so preserve eval/dropout mode
    # and checkpoint this layer whenever gradients are enabled.
    original=module.forward
    def forward(self,*args,**kwargs):
        if torch.is_grad_enabled():
            return checkpoint(original,*args,use_reentrant=False,**kwargs)
        return original(*args,**kwargs)
    module.forward=types.MethodType(forward,module)

def align_last_hidden(module,args,output):
    # GSFM utility pools the final hidden state with the input-device mask.
    hidden=getattr(output,'hidden_states',None)
    if isinstance(hidden,(tuple,list)) and hidden:
        aligned=tuple(hidden[:-1])+(hidden[-1].to('cuda:0'),)
        output.hidden_states=aligned
    return output

def partition(model):
    devices=int(os.environ.get('GENERATOR_NUM_GPUS','4'))
    if devices not in (2,4) or torch.cuda.device_count()!=devices:
        raise RuntimeError('Visible GPU count must match the two/four-GPU runtime')
    core=getattr(model,'model',None)
    if core is None or not all(hasattr(core,k) for k in ('layers','embed_tokens','norm')) or not hasattr(model,'lm_head'):
        raise ValueError('Unsupported GENERator architecture; expected model.layers/embed_tokens/norm/lm_head')
    # Keep root-level rotary computations and the prediction head on GPU0.
    model.to('cuda:0')
    n=len(core.layers)
    for i,layer in enumerate(core.layers):
        place(layer,layer_device(i,n,devices));checkpoint_layer(layer)
    place(core.norm,devices-1);place(model.lm_head,0)
    model.config.use_cache=False
    if hasattr(model,'gradient_checkpointing_disable'):model.gradient_checkpointing_disable()
    model.register_forward_hook(align_last_hidden)
    for p in model.parameters():p.requires_grad_(True)
    model._generator_four=True
    def fixed_to(self,*args,**kwargs):
        if kwargs or len(args)!=1 or str(args[0]) not in ('cuda','cuda:0'):
            raise ValueError('Refusing to collapse or cast partitioned model')
        return self
    model.to=types.MethodType(fixed_to,model)
    counts={str(i):sum(p.numel() for p in model.parameters() if p.device==torch.device('cuda',i)) for i in range(devices)}
    if not all(counts.values()):raise ValueError('Some GPUs have no parameters')
    print('GENERATOR_LAYER_PLACEMENT',devices,json.dumps(counts),flush=True)
    return model
_original_load=AutoModelForCausalLM.from_pretrained
@classmethod
def load(cls,*args,**kwargs):
    result=_original_load(*args,**kwargs)
    if isinstance(result,tuple):return partition(result[0]),result[1]
    return partition(result)
AutoModelForCausalLM.from_pretrained=load
_original_mode=adapters.set_mode
def set_mode(model,training,device):
    if getattr(model,'_generator_four',False):model.train(training);return
    return _original_mode(model,training,device)
adapters.set_mode=set_mode

def embedding_for_numpy(value):
    # NumPy cannot consume a BF16 tensor. Promotion after native pooling is
    # exact for its represented values and leaves model/training precision intact.
    return value.float() if value.dtype==torch.bfloat16 else value

_original_encode=adapters.GSFMAdapter.encode
def export_encode(self,row):
    value=_original_encode(self,row)
    if getattr(self.model,'_generator_four',False):
        return embedding_for_numpy(value)
    return value
adapters.GSFMAdapter.encode=export_encode
