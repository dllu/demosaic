"""Can a single low-rank change to existing filters carry the trained optical improvement?"""
from pathlib import Path
import json
import torch
from safetensors.torch import load_file,save_file
from safetensors import safe_open
from fixed_qualitative import sha

d=Path(__file__).resolve().parent
root=Path('docs/results')
out=root/'unified-compact-readout-controls/optics-transfer'
names=['circular-pupil-576','cfa-joint-6000']
checkpoints=[json.loads((root/n/'checkpoint.json').read_bytes())for n in names]
for c in checkpoints:assert sha(Path(c['archive']))==c['checkpoint_sha256']
a,b=[load_file(c['archive'])for c in checkpoints]
torch.set_num_threads(5)
torch.manual_seed(195726)
levels=[4,16]
states={r:{} for r in levels}
storage={r:0 for r in levels}
rows={}
for key,x in a.items():
    y=b[key];delta=y.float()-x.float();power=float(delta.square().sum());shape=delta.shape
    if key.startswith('backbone.') and delta.ndim==4 and min(delta.shape[0],delta[0].numel())>20:
        matrix=delta.flatten(1);u,s,v=torch.svd_lowrank(matrix,q=24,niter=4)
        fractions={}
        for rank in levels:
            approx=((u[:,:rank]*s[:rank])@v[:,:rank].T).reshape(shape)
            states[rank][key]=(x.float()+approx).to(x.dtype).contiguous()
            storage[rank]+=rank*(matrix.shape[0]+matrix.shape[1])
            fractions[rank]=float(s[:rank].square().sum())/max(power,1e-18)
    else:
        fractions={rank:1.0 for rank in levels}
        for rank in levels:
            states[rank][key]=y;storage[rank]+=delta.numel()
    rows[key]=dict(shape=list(shape),energy=power,retained=fractions)
with safe_open(checkpoints[0]['archive'],'pt')as f:meta=f.metadata()
result={}
for rank,state in states.items():
    path=d/f'cfa-rank-{rank}.safetensors';data={**meta,'weights':'EMA donor initialization','step':'0','backbone_donor':checkpoints[0]['checkpoint_sha256'],'update_donor':checkpoints[1]['checkpoint_sha256'],'rank':str(rank),'svd_program':sha(Path(__file__))}
    save_file(state,path,metadata=data)
    energy=sum(k['energy']for k in rows.values())
    result[rank]=dict(weight=sha(path),extra_parameters=storage[rank],retained_fraction=sum(k['energy']*k['retained'][rank] for k in rows.values())/energy)
(out/'rank-spectrum.json').write_text(json.dumps(dict(generator=sha(Path(__file__)),models=[c['checkpoint_sha256']for c in checkpoints],levels=result,layers=rows),indent=2)+'\n')
print(result,flush=True)
