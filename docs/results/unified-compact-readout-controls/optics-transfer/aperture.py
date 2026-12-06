"""Apply an optical change once per aperture to a single unified backbone."""
from pathlib import Path
import json,math,runpy,sys
import torch
import demosaic.unified_inference as unified
from fixed_qualitative import sha
from safetensors.torch import load_file
d=Path(__file__).resolve().parent
out=Path('docs/results/unified-compact-readout-controls/optics-transfer')
original=unified.load_unified
def load(path,expected_sha256,device=None):
    recipe=json.loads((out/'rank-spectrum.json').read_bytes())
    if expected_sha256!=recipe['levels']['4']['weight']:return original(path,expected_sha256,device)
    assert sha(Path(path))==expected_sha256
    base=json.loads(Path('docs/results/circular-pupil-576/checkpoint.json').read_bytes())
    assert base['checkpoint_sha256']==recipe['models'][0]
    net,state,policy=original(base['archive'],base['checkpoint_sha256'],device)
    dest=net.state_dict()
    orig={k:v.detach().clone()for k,v in dest.items()}
    values=load_file(str(path))
    delta={k:values[k].to(v)-orig[k] for k,v in dest.items()}
    last=[0.]
    def adjust(m,args,kwargs):
        width=kwargs.get('blur_sigma')
        if width is None:width=m.optical_sigma
        if width is None:g=0.
        elif isinstance(width,(tuple,list)):g=float(width[1])
        else:
            a=torch.as_tensor(width).reshape(-1,3)[:,1]
            if not (a==a[0]).all():raise ValueError('Group observations by calibrated aperture for this experiment')
            g=float(a[0])
        alpha=1-math.exp(-.5*(math.pi*g)**2)
        if alpha!=last[0]:
            with torch.no_grad():
                for k,v in dest.items():torch.add(orig[k],delta[k],alpha=alpha,out=v)
            last[0]=alpha
    net.register_forward_pre_hook(adjust,with_kwargs=True)
    return net,dict(state,loaded_sha256=expected_sha256,parent=base['checkpoint_sha256'],wrapper=sha(Path(__file__))),policy
if __name__=='__main__':
    unified.load_unified=load;sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')
