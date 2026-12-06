"""Replay a source-bound signed green-covariance conditioning pilot."""
from pathlib import Path
import hashlib,json,runpy,sys
import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from conditioning import coordinates
import demosaic.unified_inference as unified
original=unified.load_unified
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(path,expected_sha256,device=None):
    with safe_open(path,framework='pt') as f:meta=f.metadata()
    if (meta or {}).get('weights')!='EMA of measured camera conditioning':return original(path,expected_sha256,device)
    assert sha(path)==expected_sha256 and sha(Path(__file__).with_name('conditioning.py'))==meta['conditioning']
    parent=json.loads(Path('docs/results/circular-pupil-576/checkpoint.json').read_bytes());assert parent['checkpoint_sha256']==meta['parent']
    model,binding,policy=original(parent['archive'],meta['parent'],device)
    dev=next(model.parameters()).device;tables=load_file(str(path),str(dev));scale=tables['scale'];table=tables['table']
    layers=[model.backbone.m_down1[0].res[0],model.backbone.m_up1[1].res[0]];sizes=[q.out_channels for q in layers]
    assert table.shape in [(sum(sizes),3),(sum(sizes),7)] and scale.shape==(sum(sizes),)
    weight=(scale[:,None]*table)[:,:,None,None]
    def apply(m,args):
        x,_,c=args[:3]
        if c.ndim==1:c=c[None].expand(len(x),-1)
        shot=torch.as_tensor(m.shot,device=dev).reshape(-1);read=torch.as_tensor(m.read,device=dev).reshape(-1)
        shot,read=torch.broadcast_tensors(shot,read)
        spectral=coordinates(x,c,shot,read,table.shape[1]==7)
        shift=F.interpolate(F.conv2d(spectral,weight),scale_factor=2,mode='bilinear',align_corners=False)
        m._photo_shifts=shift.split(sizes,1)
    model.register_forward_pre_hook(apply)
    for i,layer in enumerate(layers):
        def modify(m,args,y,idx=i):
            s=model._photo_shifts[idx];dh,dw=y.shape[-2]-s.shape[-2],y.shape[-1]-s.shape[-1]
            return y+(F.pad(s,(0,dw,0,dh),mode='replicate') if dh or dw else s).to(y.dtype)
        layer.register_forward_hook(modify)
    return model,dict(binding,loaded_sha256=expected_sha256,step=384,weights=meta['weights'],parent=meta['parent'],runner=sha(__file__)),policy
if __name__=='__main__':
    unified.load_unified=load;sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')
