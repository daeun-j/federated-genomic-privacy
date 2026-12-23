"""Checkpoint-preserving fixed-panel 2,048-token scBERT length control.

The immutable full-axis views are verified first. A compact derived view retains
2,047 fixed shadow-selected genes plus the original final cell token. Gene2vec
rows are gathered by original gene identity; embeddings/head are never resized.
"""
import json,hashlib
from pathlib import Path
import torch
PROFILE='scbert_length_control_2048_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def configure_profile(paths):
 """Select 2,047 genes from shadow training cells and retain the cell token."""
 import gzip
 import numpy as np
 from .common import load,save
 root=Path(paths['work_root'])
 source=Path(paths['data_root'])/paths['arms']['GEFM']/'native_inputs/scbert/native_input_summary.json'
 summary=load(source);entry=summary['models']['scbert'];base=source.parent
 probes=base/entry['probes_file']['path'];cells=base/entry['cells_file']['path']
 assert sha(probes)==entry['probes_file']['sha256'] and sha(cells)==entry['cells_file']['sha256']
 selected=set();donors=set()
 with gzip.open(probes,'rt') as stream:
  for line in stream:
   row=json.loads(line)
   if row['split']=='shadow_train':selected.update(row['cell_view_ids']);donors.add(row['donor_id'])
 first=np.zeros(16906,dtype=np.float64);second=first.copy();seen=set()
 with gzip.open(cells,'rt') as stream:
  for line in stream:
   row=json.loads(line)
   if row['cell_view_id'] not in selected:continue
   assert len(row['input_ids'])==16907
   values=np.asarray(row['input_ids'][:-1],dtype=np.float64)
   first+=values;second+=values*values;seen.add(row['cell_view_id'])
 if seen!=selected or not seen:raise ValueError('Incomplete shadow-only gene panel source')
 variance=np.maximum(0,second/len(seen)-(first/len(seen))**2)
 positions=sorted(np.argsort(-variance,kind='stable')[:2047].tolist())+[16906]
 panel=root/'scbert_panel.json'
 value=dict(profile=PROFILE,positions=positions,effective_tokens=2048,selection_roles=['shadow_train'],
   selection_rule='highest expression-bin variance; stable ties; checkpoint gene order retained',
   target_data_used=False,source_summary_sha256=sha(source),source_cells_sha256=sha(cells),
   source_probes_sha256=sha(probes),shadow_training_donors=len(donors))
 save(panel,value,frozen=True)
 profile=dict(profile=PROFILE,effective_tokens=2048,native_checkpoint_gene_axis=16907,
   panel_file=str(panel),panel_sha256=sha(panel),runtime_sha256=sha(__file__),
   mask_policy='restrict original fixed masks to the panel; minimum one prediction per cell')
 files=[root/'model_configs/scbert.json']+list((root/'branch_configs/scbert').glob('*.json'))
 for path in files:
  c=load(path);c.update(max_tokens=2048,length_control_profile=profile)
  save(path,c)

def profile_binding(c):
 p=c.get('length_control_profile')
 if not p or p.get('profile')!=PROFILE:raise ValueError('Explicit length-control profile required')
 if sha(p['panel_file'])!=p['panel_sha256']:raise ValueError('Length-control panel changed')
 if sha(__file__)!=p['runtime_sha256']:raise ValueError('Length-control implementation changed')
 return p

class ProjectedView:
 def __init__(self,source,positions,output):
  self.source=source;self.positions=positions;self.cells={};mapping={old:new for new,old in enumerate(positions)}
  duplicates={};cross_donor=0;empty=0
  for key,cell in source.cells.items():
   ids=[cell['input_ids'][i] for i in positions]
   values=None if cell['values'] is None else [cell['values'][i] for i in positions]
   masks=[mapping[i] for i in cell['evaluation_mask_positions'] if i in mapping]
   self.cells[key]={'input_ids':ids,'values':values,'evaluation_mask_positions':masks}
   h=hashlib.sha256(bytes(ids)).hexdigest();owner=cell['donor_id']
   if h in duplicates and duplicates[h]!=owner:cross_donor+=1
   else:duplicates[h]=owner
   empty+=not any(x not in (0,6) for x in ids[:-1])
  # The complete original view has already passed its immutable hash/identity
  # checks. Retaining a second full token copy serves no purpose after projection.
  source.cells={}
  out=Path(output);out.mkdir(parents=True,exist_ok=True)
  (out/'LENGTH_VIEW_AUDIT.json').write_text(json.dumps({'profile':PROFILE,'effective_tokens':2048,'retained_cells':len(self.cells),'projected_cross_donor_cell_duplicates':cross_donor,'zero_expressed_panel_cells':empty,'cells_dropped':0,'target_data_used_for_panel_selection':False,'original_source_integrity_verified_before_projection':True,'source_summary_sha256':source.summary_sha256},indent=2)+'\n')
 def __getattr__(self,name):return getattr(self.source,name)
 def metadata(self):
  result=self.source.metadata()
  result.update(max_tokens=2048,source_full_axis_tokens=16907,cell_views=len(self.cells),input_view_profile=PROFILE,checkpoint_contract_describes_source_full_axis=True,derived_view_keeps_all_cells=True)
  return result
 def tokens_for_probe(self,row):
  p=self.source._bound_probe(row)
  return [(self.cells[k]['input_ids'],self.cells[k]['values']) for k in p['cell_view_ids']]
 def validate_configuration(self,c):
  profile_binding(c)
  if c.get('max_tokens')!=2048:raise ValueError('Length-control input must be 2048')
  return self.source.validate_configuration({**c,'max_tokens':16907})
 def masks_for_probe(self,row):
  p=self.source._bound_probe(row)
  return [self.cells[k]['evaluation_mask_positions'] for k in p['cell_view_ids']]

def bind_gene_positions(module,positions):
 cls=type(module)
 if not getattr(cls,'_length2048_forward_installed',False):
  old_forward=cls.forward
  def forward(layer,x):
   indices=getattr(layer,'_length_control_positions',None)
   return old_forward(layer,x) if indices is None else layer.emb(indices.to(x.device))
  cls.forward=forward;cls._length2048_forward_installed=True
 module.register_buffer('_length_control_positions',torch.tensor(positions,dtype=torch.long),persistent=False)
 assert module.emb.weight.shape[0]==16907

_installed=False

def install():
 global _installed
 if _installed:return
 _installed=True
 from fedgfm_privacy.core.native_gefm import NativeGEFMAdapter as A
 from fedgfm_privacy.core import native_preflight as V,ordered_gates as O,training as T
 def extended(original,c):
  p=profile_binding(c)
  return hashlib.sha256(json.dumps({'native_full_input_binding':original(c),'length_control':p},sort_keys=True).encode()).hexdigest()
 native_binding=V.native_binding;original_binding=O.original_binding
 V.native_binding=lambda c:extended(native_binding,c)
 O.original_binding=lambda c:extended(original_binding,c)
 original_init=A.__init__;original_tokens=A._tokens;original_batch=A._batch;original_metadata=A.metadata
 def init(self,config,rows):
  p=profile_binding(config);panel=json.loads(Path(p['panel_file']).read_text());positions=panel['positions']
  if len(positions)!=2048 or positions[-1]!=16906:raise ValueError('Incorrect panel/CLS positions')
  if config.get('max_tokens')!=2048:raise ValueError('Explicit effective token budget must be 2048')
  original_init(self,{**config,'max_tokens':16907},rows)
  self.config=config;self.max_len=2048
  if self.kind!='scbert':raise ValueError('This runtime is scoped to scBERT only')
  self._length_positions=positions
  if self.frozen_view is not None:self.frozen_view=ProjectedView(self.frozen_view,positions,config['output'])
  bind_gene_positions(self.model.pos_emb,positions)
  print('SCBERT_LENGTH_CONTROL_INPUT 2048; original gene2vec rows retained; no checkpoint resize',flush=True)
 def tokens(self,row):
  arrays=original_tokens(self,row)
  if self.frozen_view is not None:return arrays
  return [([ids[i] for i in self._length_positions],None if values is None else [values[i] for i in self._length_positions]) for ids,values in arrays]
 def batch(self,model,row):
  ids,values,eligible,padding=original_batch(self,model,row)
  assert ids.shape[1]==2048
  # Keep every cell. A cell with no expressed panel gene predicts a zero bin
  # at the first panel gene instead of being silently discarded.
  empty=~eligible.any(dim=1)
  if empty.any():eligible[empty,0]=True
  return ids,values,eligible,padding
 def metadata(self):
  result=original_metadata(self);result.update(input_view_profile=PROFILE,effective_input_tokens=2048,native_checkpoint_gene_axis=16907,checkpoint_embeddings_resized=False,shadow_selected_panel_sha256=self.config['length_control_profile']['panel_sha256'],native_full_input_equivalence_claimed=False)
  return result
 A.__init__=init;A._tokens=tokens;A._batch=batch;A.metadata=metadata
 original_scores=T.score_candidates
 def scores(*args,**kwargs):
  rows=original_scores(*args,**kwargs)
  for r in rows:r.update(input_view_profile=PROFILE,effective_input_tokens=2048)
  return rows
 T.score_candidates=scores
 from fedgfm_privacy.core import utility as U
 original_evaluate=U.evaluate_embeddings
 def evaluate(*args,**kwargs):
  result=original_evaluate(*args,**kwargs);result.update(input_view_profile=PROFILE,effective_input_tokens=2048);return result
 U.evaluate_embeddings=evaluate
 print('SCBERT_LENGTH2048_RUNTIME_READY; profile-bound controls/preflight required',flush=True)
