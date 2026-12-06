from pathlib import Path
import json,hashlib
import torch,numpy as np
from conditioning import coordinates
from demosaic.cfa import color_indices,PATTERNS,mosaic
here=Path(__file__).parent;torch.set_num_threads(2)
g=torch.Generator().manual_seed(295428);h=128;n=32;y,x=torch.meshgrid(torch.arange(h),torch.arange(h),indexing='ij');cols=torch.stack([color_indices(k)for k in PATTERNS]).repeat(8,1)
results=[]
for run in range(12):
 bright=torch.exp2(-9+6*torch.rand(n,1,1,1,generator=g));a=torch.exp2(-15+6*torch.rand(n,1,1,1,generator=g));v=(a*(.5+8*torch.rand(n,1,1,1,generator=g)))**2
 freq=.05+.23*torch.rand(n,1,1,1,generator=g);theta=2*torch.pi*torch.rand(n,1,1,1,generator=g);phi=2*torch.pi*torch.rand(n,1,1,1,generator=g)
 wire=(torch.cos(2*torch.pi*freq*(x*theta.cos()+y*theta.sin())+phi)+.75*torch.cos(2*torch.pi*freq*(-x*theta.sin()+y*theta.cos())+phi))*(x<h//2)
 for amplitude in (0.,.20,.48):
  intensity=bright*(1+amplitude*wire);rgb=intensity.expand(-1,3,-1,-1);expect=mosaic(rgb,cols)
  z=torch.poisson(expect/a,generator=g)*a+torch.randn(expect.shape,generator=g)*v.sqrt()
  ax=coordinates(z,cols,a.flatten(),v.flatten(),True)
  assert torch.isfinite(ax).all() and ax[:,5:].abs().max()<=1
  groups={k:ax[:,5:,10:-10,s].mean((2,3)).tolist() for k,s in [('interior',slice(8,24)),('exterior',slice(40,56))]}
  results.append(dict(run=run,amplitude=amplitude,**groups))
p=here/'nulls.json';p.write_text(json.dumps(dict(rows=results,method=hashlib.sha256((here/'conditioning.py').read_bytes()).hexdigest(),program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))+'\n')
for amp in (0.,.2,.48):print(amp,{k:np.mean([v[k]for v in results if v['amplitude']==amp],axis=(0,1)).tolist()for k in ('interior','exterior')})
