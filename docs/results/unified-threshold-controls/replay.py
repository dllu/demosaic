"""Replay the threshold calibration on the physical parent with its archived full precision tables."""
from pathlib import Path
import hashlib,json,runpy,sys
import torch
from safetensors import safe_open
from safetensors.torch import load_file
import demosaic.unified_inference as unified

base_load=unified.load_unified
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(path, expected_sha256, device=None):
    with safe_open(path,framework='pt') as f:meta=f.metadata() or {}
    if meta.get('weights')!='EMA of internal activation thresholds':
        return base_load(path,expected_sha256,device)
    if sha(path)!=expected_sha256:raise ValueError('Threshold digest mismatch')
    parent=json.loads(Path('docs/results/circular-pupil-576/checkpoint.json').read_bytes())
    if parent['checkpoint_sha256']!=meta['threshold_parent']:raise ValueError('Parent digest mismatch')
    model,binding,policy=base_load(parent['archive'],meta['threshold_parent'],device)
    dev=next(model.parameters()).device
    tables=load_file(str(path),str(dev));scale=tables['scale'];table=tables['table']
    layers=[block.res[0] for stage in (model.backbone.m_up2,model.backbone.m_up1) for block in list(stage.children())[1:]]
    widths=[layer.out_channels for layer in layers]
    if set(tables)!={'scale','table'} or table.shape not in ((1,sum(widths)),(3,sum(widths))) or scale.shape!=(sum(widths),):raise ValueError('Unexpected calibration dimensions')
    def prepare(m,args):
        shot=torch.as_tensor(m.shot,device=dev,dtype=torch.float32).reshape(-1,1)
        read=torch.as_tensor(m.read,device=dev,dtype=torch.float32).reshape(-1,1)
        shot,read=torch.broadcast_tensors(shot,read)
        noise=read.sqrt()
        black=torch.tanh(torch.log2((noise+1/65535)/.001)/3)
        gray=torch.tanh(torch.log2((torch.sqrt(.18*shot+noise.square())+1/65535)/.009)/3)
        axes=torch.cat((torch.ones_like(shot),black,gray),1)[:,:table.shape[0]]
        m._threshold_shifts=((axes@table)*scale[None]).split(widths,1)
    model.register_forward_pre_hook(prepare)
    for i,layer in enumerate(layers):
        layer.register_forward_hook(lambda mod,args,y,i=i:y+model._threshold_shifts[i][:,:,None,None].to(y.dtype))
    return model,dict(binding,loaded_sha256=expected_sha256,step=int(meta['step']),weights=meta['weights'],parent=meta['threshold_parent'],calibration_runner=sha(__file__)),policy
if __name__=='__main__':
    unified.load_unified=load
    sys.argv=sys.argv[1:]
    runpy.run_path(sys.argv[0],run_name='__main__')
