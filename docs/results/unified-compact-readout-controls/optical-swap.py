"""Attribute plaque sharpness to the conditional PSF weights versus the other learned filters."""
from pathlib import Path
import json, sys, hashlib, gzip
import torch
import numpy as np
from safetensors.torch import load_file
from fixed_qualitative import sha
from demosaic.precision import ieee_fp32

d=Path(__file__).resolve().parent
r=d.parent
root=Path('docs/results')
out=root/'unified-compact-readout-controls'
script=r/'shared-plaque/plaque.py'
scope={'__name__':'observation','__file__':str(script)}
exec(script.read_text().split("weights={sys.argv")[0],scope)
parent='circular-pupil-576';student='channel-student-512'
checkpoints={name:json.loads((root/name/'checkpoint.json').read_bytes())for name in (parent,student)}
weights={n:load_file(ck['archive'])for n,ck in checkpoints.items()}
for n,ck in checkpoints.items():assert sha(Path(ck['archive']))==ck['checkpoint_sha256']
proposal=next(v for v in json.loads((root/student/'fit.json').read_bytes())['proposals'] if v['label']=='proposal-48')
indices=proposal['retained_indices']
rows={}; identity={}; case=scope['case']; sigma=scope['sigma'].tolist();star=scope['star']
with torch.inference_mode(),ieee_fp32():
 for tag,donor in [(parent,parent),(parent,student),(student,student),(student,parent)]:
    ck=checkpoints[tag];net,_,policy=scope['load_mode']('unified',Path(ck['archive']),ck['checkpoint_sha256'])
    net.saturation_cutoff=scope['detector_cutoffs'](scope['meta']);swaps=[]
    if tag!=donor:
        p=dict(net.named_parameters())
        for stage,layer in [('m_up1','full_scale'),('m_up2','half_scale')]:
            k='backbone.optical_decoder.'+layer+'.weight';dst=p[k].chunk(4);other=weights[donor][k].to(device=dst[0].device,dtype=dst[0].dtype).chunk(4)
            for i,(a,b) in enumerate(zip(dst,other,strict=True)):
                ids=indices[f'backbone.{stage}.{i+1}']
                if tag==parent:delta=b-a[ids];a.index_copy_(0,torch.tensor(ids,device=a.device),b)
                else:delta=b[ids]-a;a.copy_(b[ids])
                swaps.append(float(delta.abs().max()))
    result={}
    for label,blur in [('zero',[0.0]*3),('f9',sigma)]:
        net.optical_sigma=blur
        y,_=scope['restore_tiled'](net,scope['raw'],scope['col'],wb=scope['wb'],matrix=scope['mat'],roi=case['sensor_xywh'],**case['noise'],lens_profile=scope['field'],**policy)
        arr=y.numpy();sig=hashlib.sha256(arr.tobytes()).hexdigest()
        edges=[scope['edge_metrics'](arr,star['row_in_crop'],cen,h,side)for cen,ds in zip(star['centers_in_crop'],star['dark_window_distances'],strict=True)for side,h in zip((-1,1),ds,strict=True)]
        result[label]=dict(width=float(np.median([x['width_rgb']for x in edges])),spread=float(np.median([x['midpoint_spread']for x in edges])),linear=sig,edges=edges)
        if label=='zero':
            if tag in identity:assert identity[tag]==sig
            identity[tag]=sig
    rows[tag+' with '+donor]=dict(backbone=ck['checkpoint_sha256'],optical=checkpoints[donor]['checkpoint_sha256'],max_abs_parameter_delta=max(swaps,default=0),results=result)
    del net
p=out/'optical-swap.json';p.write_text(json.dumps(dict(program=sha(Path(__file__)),observation=sha(script),source=sha(scope['cap']),case=case['sensor_xywh'],refined_field=scope['prior']['profile'],noise=case['noise'],display_ev=case['display_ev'],sigma=sigma,selection=sha(root/student/'fit.json'),rows=rows),indent=2)+'\n')
print({k:[v['results'][t]['width'] for t in ('zero','f9')] for k,v in rows.items()},flush=True)
