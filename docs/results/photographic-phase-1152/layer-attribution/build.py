"""Fold reversals of trained layers into the same parent for causal measurement."""
from pathlib import Path
from safetensors.torch import load_file,save_file
from safetensors import safe_open
import torch,json
from fixed_qualitative import sha
d=Path(__file__).parent;r=Path('docs/results')
def load(k):
 j=json.loads((r/k/'checkpoint.json').read_bytes());p=Path(j['archive']);assert sha(p)==j['checkpoint_sha256']
 return p,load_file(p),j['checkpoint_sha256']
start,a,h0=load('partition-control-384');end,b,h1=load('photographic-phase-1152')
with safe_open(end,'pt') as f:meta=f.metadata()
keys={k for k in b if not torch.equal(a[k],b[k])}
assert keys and all(k in {'stem.weight','backbone.m_tail.weight','backbone.m_head.weight'} or any(k.startswith('backbone.m_'+group+'.') for group in ('down1','up1','up2')) for k in keys)
groups={'entry':('stem.weight','backbone.m_head.weight','backbone.m_down1.'),'upper-decoder':('backbone.m_up1.','backbone.m_up2.')}
# The two complementary input/decoder arms exclude the independently changed tail.
cases=['trained-except-gates','trained-except-tail','entry-only','upper-decoder-only','tail-only']
receipt={}
for mode in cases:
 result={}
 for k in b:
  if mode=='trained-except-gates':
   result[k]=torch.cat((b[k][:3],a[k][3:])) if k=='backbone.m_tail.weight' else b[k]
  elif mode=='trained-except-tail':result[k]=a[k] if k=='backbone.m_tail.weight' else b[k]
  elif mode.endswith('-only'):
   selected=k=='backbone.m_tail.weight' if mode=='tail-only' else k.startswith(groups[mode.removesuffix('-only')])
   result[k]=b[k] if selected else a[k]
 new=d/(mode+'.safetensors')
 save_file(result,new,metadata={**meta,'diagnostic_parent':h0,'diagnostic_ema':h1,'diagnostic_recipe':mode})
 receipt[mode]=dict(sha256=sha(new),changed_from_parent=[k for k,v in result.items() if not torch.equal(v,a[k])])
(d/'recipes.json').write_text(json.dumps(dict(program=sha(Path(__file__)),original=h0,trained=h1,paths=receipt),indent=2)+'\n')
