"""Pack the measured rank-four filter change and reproduce the selected sensor model."""
from pathlib import Path
import json
import shutil
import torch
from safetensors.torch import load_file,save_file
from fixed_qualitative import sha

d=Path(__file__).resolve().parent
out=Path("docs/results/unified-compact-readout-controls/optics-transfer")
parents=[json.loads(Path('docs/results',n,'checkpoint.json').read_bytes()) for n in ('circular-pupil-576','cfa-joint-6000')]
p,q=[load_file(c['archive'])for c in parents]
for c in parents:assert sha(Path(c['archive']))==c['checkpoint_sha256']
study=json.loads((out/'rank-spectrum.json').read_bytes());rank=4;w=d/'cfa-rank-4.safetensors';assert sha(w)==study['levels']['4']['weight']
known=load_file(w);torch.manual_seed(195726);torch.set_num_threads(5);packed={};maxerr=0
for k,x in p.items():
    v=q[k];t=v.float()-x.float()
    if k.startswith('backbone.') and t.ndim==4 and min(len(t),t[0].numel())>20:
        u,s,r=torch.svd_lowrank(t.flatten(1),q=24,niter=4)
        a=(u[:,:rank]*s[:rank]).contiguous();b=r[:,:rank].T.contiguous()
        packed[k+'.left']=a;packed[k+'.right']=b
        y=(x.float()+(a@b).reshape_as(x)).to(x.dtype)
    else:
        packed[k]=v;y=v
    maxerr=max(maxerr,float((known[k].float()-y.float()).abs().max()))
assert maxerr==0,maxerr
n=sum(t.numel() for t in packed.values());assert n==study['levels']['4']['extra_parameters']
arc=Path(parents[1]['archive']).parent/'optical-filter-study';arc.mkdir(exist_ok=True)
f=arc/'rank4.safetensors';metadata=dict(rank='4',base=parents[0]['checkpoint_sha256'],donor=parents[1]['checkpoint_sha256'],source=sha(Path(__file__)),merged_weight=sha(w))
if not f.exists():save_file(packed,f,metadata=metadata)
check=load_file(f);assert check.keys()==packed.keys() and all(torch.equal(v,check[k])for k,v in packed.items())
(out/'factor-archive.json').write_text(json.dumps(dict(program=sha(Path(__file__)),archive=str(f),sha256=sha(f),packed_bytes=f.stat().st_size,extra_parameters=n,max_parameter_error=maxerr,**metadata),indent=2)+'\n')
print(n,f.stat().st_size,maxerr)
