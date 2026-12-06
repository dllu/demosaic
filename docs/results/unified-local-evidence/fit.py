"""Fit within two existing DRUNet stages using physically calibrated green measurements."""
from pathlib import Path
import sys,json,time,math,tarfile,hashlib
import numpy as np,torch
from torch.nn import functional as F
from fixed_qualitative import sha
from demosaic.precision import ieee_fp32
from conditioning import coordinates
d=Path(__file__).resolve().parent;r=d.parent
src=r/'texture-transfer/fit.py';s=src.read_text();env={'__file__':str(src),'__name__':'transfer_sampler'}
exec(s[:s.index('def infer(')],env)
exec(s[s.index('def losses('):s.index('rows=[];first=')],env)
model=env['model'];draw=env['draw'];losses=env['losses'];mode=sys.argv[1];steps=384
sites=[model.backbone.m_down1[0].res[0],model.backbone.m_up1[1].res[0]]
widths=[v.out_channels for v in sites]
w={i:torch.zeros((sum(widths),i),device='cuda',requires_grad=True) for i in (3,7)}
ema={i:v.detach().clone() for i,v in w.items()};opt={i:torch.optim.AdamW([v],lr=.01,weight_decay=0) for i,v in w.items()}
def predict(z,table=None):
    model.set_noise(z['shot'],z['read']);hooks=[]
    if table is not None:
        cond=coordinates(z['raw'],z['colors'],z['shot'],z['read'],table.shape[1]==7)
        shifts=F.conv2d(cond,(scale[:,None]*table)[:,:,None,None])
        shifts=F.interpolate(shifts,scale_factor=2,mode='bilinear',align_corners=False).split(widths,1)
        for layer,shift in zip(sites,shifts,strict=True):
            def apply(m,args,out,s=shift):
                dh,dw=out.shape[-2]-s.shape[-2],out.shape[-1]-s.shape[-1]
                return out+(F.pad(s,(0,dw,0,dh),mode='replicate') if dh or dw else s).to(out.dtype)
            hooks.append(layer.register_forward_hook(apply))
    try:return model(z['raw'],None,z['colors'],z['wb'],z['matrix'],lens_offsets=z['field'],prior_present=z['available'],blur_sigma=z['blur_prior'],sensor_frame=z.get('sensor_frame'),saturation_cutoff=z['saturation_cutoff'])
    finally:
        for h in hooks:h.remove()
state=d/'state.pt';rows=[];first=0;prior=0.
binding=dict(checkpoint=sha(env['ck']),training=sha(src),program=sha(Path(__file__)),conditioning=sha(d/'conditioning.py'),source=sha(d/'source.tar.xz'),layers=['m_down1.0.res.0','m_up1.1.res.0'],widths=widths,calibration='per-channel training RMS',objective=sha(Path('scripts/photographic_phase_risk.py')),lr=.01,steps=steps)
with ieee_fp32():
 if mode=='bench' or not state.exists():
    data=[[] for q in sites];handles=[q.register_forward_hook(lambda m,args,y,j=i:data[j].append(y.detach().square().mean((0,2,3)))) for i,q in enumerate(sites)]
    with torch.no_grad():
        for i in range(12):predict(draw(68412+i,False)[0])
    for h in handles:h.remove()
    scale=torch.cat([torch.stack(v).mean(0).sqrt().clamp_min(1e-6)for v in data])
 else:
    st=torch.load(state,map_location='cuda',weights_only=True);assert st['binding']==binding;scale=st['scale'];first=st['step'];prior=st['seconds'];rows=st['rows']
    for i,t in w.items():t.data.copy_(st['raw'][i]);ema[i].copy_(st['ema'][i]);opt[i].load_state_dict(st['optimizer'][i])
 if mode in ('fit','bench'):
    end=steps if mode=='fit' else 6;clock=time.monotonic()
    for i in range(first,end):
        z,k,ids=draw(806412+i,False);row=dict(step=i+1,kind=k,sources=ids,examples=len(z['raw']))
        for arm,table in w.items():
            opt[arm].zero_grad(set_to_none=True)
            y=predict(z,table);loss,metrics=losses(y,z,k);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([table],2,error_if_nonfinite=True)
            opt[arm].param_groups[0]['lr']=.001+.009*(1+math.cos(math.pi*i/steps))/2;opt[arm].step()
            ema[arm].lerp_(table.detach(),.035);row[str(arm)]=dict(norm=float(norm),metrics=metrics)
        rows.append(row)
        if (i+1)%24==0 or mode=='bench':print(i+1,k,flush=True)
        if (i+1)%24==0 and mode=='fit':
            torch.cuda.synchronize();seconds=prior+time.monotonic()-clock
            tmp=state.with_suffix('.tmp');torch.save(dict(step=i+1,seconds=seconds,binding=binding,rows=rows,scale=scale,raw={i:t.detach() for i,t in w.items()},ema=ema,optimizer={i:o.state_dict()for i,o in opt.items()}),tmp);tmp.replace(state)
    torch.cuda.synchronize();(d/(mode+'.json')).write_text(json.dumps(dict(step=end,device=torch.cuda.get_device_name(),seconds=prior+time.monotonic()-clock,peak_gb=torch.cuda.max_memory_allocated()/1e9,examples=sum(k['examples'] for k in rows),binding=binding,state=sha(state) if mode=='fit' else None),indent=2)+'\n')
 else:
    assert mode=='check' and first==steps
    rows=[]
    with torch.inference_mode():
     for i in range(144):
        z,k,ids=draw(591216+i,True);row=dict(kind=k,sources=ids,shot=z['shot'].tolist(),read=z['read'].tolist())
        for name,table in [('parent',None),('exposure',ema[3]),('local',ema[7])]:row[name]=losses(predict(z,table),z,k)[1]
        rows.append(row)
    (d/'heldout.json').write_text(json.dumps(dict(binding=binding,state=sha(state),rows=rows))+'\n')
