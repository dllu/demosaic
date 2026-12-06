"""Control study: shift existing decoder ReLU thresholds from shot/read calibration."""
from pathlib import Path
import sys,hashlib,json,time,math,tarfile
import torch,numpy as np
from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified
from demosaic.color import render
from fixed_qualitative import sha
from photographic_phase_risk import photographed_phase_risk
from coupled_sensor_training import intervention_loss
from demosaic.unified_gat import signed_gat

d=Path(__file__).resolve().parent;r=d.parent
# Use the same admitted source split, acquisition and optical simulator as the paired phase study.
source=r/'photographic-moments/fit.py'
src=source.read_text();startup=src[:src.index('def infer(')].replace("d=Path(__file__).resolve().parent","d=Path(__file__).resolve().parent").replace("tag='partition-control-384'","tag='circular-pupil-576'")
env={'__file__':str(source),'__name__':'exposures'}
exec(compile(startup,str(source),'exec'),env)
model=env['model'];draw=env['draw'];ck=env['ck'];mode=sys.argv[1]
targets=[m.res[0] for s in [model.backbone.m_up2,model.backbone.m_up1] for m in list(s.children())[1:]]
widths=[m.out_channels for m in targets];size=sum(widths)
state=d/'state.pt';result=d/'holdout.json';steps=480;maps={k:torch.zeros((k,size),device='cuda',requires_grad=True) for k in [1,3]}
avg={k:v.detach().clone() for k,v in maps.items()};opt={k:torch.optim.AdamW([v],lr=.015,weight_decay=0.) for k,v in maps.items()}
gain=[];seen=[];first=0;seconds=0.
def predict(b,weights=None):
 model.set_noise(b['shot'],b['read'])
 handles=[]
 if weights is not None:
  a=b['shot'].reshape(-1,1);noise=b['read'].reshape(-1,1).sqrt()
  black=torch.tanh(torch.log2((noise+1/65535)/.001)/3)
  gray=torch.tanh(torch.log2((torch.sqrt(.18*a+noise.square())+1/65535)/.009)/3)
  axes=torch.cat((torch.ones_like(a),black,gray),1)[:,:weights.shape[0]]
  shifts=((axes@weights)*scale[None]).split(widths,1)
  for layer,v in zip(targets,shifts,strict=True):
   handles.append(layer.register_forward_hook(lambda mod,args,out,off=v:out+off[:,:,None,None].to(out.dtype)))
 try:
  return model(b['raw'],None,b['colors'],b['wb'],b['matrix'],lens_offsets=b['field'],prior_present=b['available'],blur_sigma=b['blur_prior'],sensor_frame=b.get('sensor_frame'),saturation_cutoff=b['saturation_cutoff'])
 finally:
  for h in handles:h.remove()
def evaluate(y,b,k):
 cut=(...,slice(10,-10),slice(10,-10));truth=b['target'];err=(y-truth)[cut].square();mask=b.get('mask')
 err=err.mean((1,2,3)) if mask is None else (err*mask[cut]).sum((1,2,3))/mask[cut].sum((1,2,3)).clamp_min(1)
 floor=(2/65535)**2;val=(err+floor).log().mean()
 metrics=dict(sensor=float((-10*(err.detach()+floor).log10()).mean()))
 if mask is None:
  view=(render(y,b['wb'],b['matrix'])-render(truth,b['wb'],b['matrix']))[cut].square().mean((1,2,3))
  val=.45*val+.55*(view+floor).log().mean();metrics['display']=float((-10*(view.detach()+floor).log10()).mean())
 if k.startswith('photographic'):
  repeats=y.reshape(2,4,*y.shape[1:]);variance=b['shot'][:,None,None,None]*truth.clamp_min(0)+b['read'][:,None,None,None]
  phase=photographed_phase_risk(repeats[cut],truth[:4][cut],variance[:4][cut])
  repeat=.5*(repeats[0]-repeats[1])[cut].square().mean((1,2,3))
  val=val+phase+.12*(repeat+floor).log().mean()
  metrics.update(phase=float(phase.detach()),repeat=float((-10*(repeat.detach()+floor).log10()).mean()))
 return val,metrics
binding=dict(parent=sha(ck),program=sha(Path(__file__)),sampler=sha(source),phase=sha(Path('scripts/photographic_phase_risk.py')),source_split=env['ns']['fold'](''),steps=steps,blocks=widths,axes=['constant','tanh(log2((read_sd+1/65535)/.001)/3)','tanh(log2((sqrt(.18*shot+read_var)+1/65535)/.009)/3)'],source_programs={str(q):sha(q) for q in [env['stage']/'train.py',env['stage']/'samples.py',env['part']/'train.py']})
def sample(i,held):return draw(i+12*16001,held)
with ieee_fp32():
 if state.exists() and mode!='bench':
  st=torch.load(state,map_location='cuda',weights_only=True);assert binding==st['binding']
  for k,x in maps.items():x.data.copy_(st['maps'][k]);avg[k].copy_(st['avg'][k]);opt[k].load_state_dict(st['opt'][k])
  scale=st['scale'];first=st['step'];seconds=st['seconds'];seen=st['seen']
 else:
  # Normalize each threshold by its own typical activation on fresh training examples.
  mag=[[] for m in targets]
  handles=[m.register_forward_hook(lambda mod,args,y,j=i:mag[j].append(y.detach().square().mean((0,2,3)))) for i,m in enumerate(targets)]
  with torch.no_grad():
   for i in range(12):
    batch,kind,ids=sample(i,False);predict(batch)
  for h in handles:h.remove()
  scale=torch.cat([torch.stack(v).mean(0).sqrt().clamp_min(1e-6) for v in mag])
 if mode in ('fit','bench'):
  assert (d/'source.tar.xz').exists()
  stop=steps if mode=='fit' else 6;tick=time.monotonic()
  for i in range(first,stop):
   batch,kind,ids=sample(12*180+i,False);row=dict(step=i+1,source=ids,kind=kind,examples=len(batch['raw']))
   for k,table in maps.items():
    opt[k].zero_grad(set_to_none=True);y=predict(batch,table);loss,m=evaluate(y,batch,kind)
    loss.backward();grad=torch.nn.utils.clip_grad_norm_([table],3,error_if_nonfinite=True)
    opt[k].param_groups[0]['lr']=.001+.009*(1+math.cos(math.pi*i/steps))/2
    opt[k].step();avg[k].lerp_(table.detach(),.04);row[str(k)]=dict(gradient=float(grad),metrics=m)
   seen.append(row)
   if (i+1)%24==0 or mode=='bench':print(row['step'],kind,flush=True)
   if mode=='fit' and (i+1)%24==0:
    torch.cuda.synchronize();st=dict(binding=binding,step=i+1,seconds=seconds+time.monotonic()-tick,seen=seen,scale=scale,maps={k:v.detach() for k,v in maps.items()},avg=avg,opt={k:o.state_dict() for k,o in opt.items()})
    tmp=state.with_suffix('.tmp');torch.save(st,tmp);tmp.replace(state)
  torch.cuda.synchronize();(d/(mode+'.json')).write_text(json.dumps(dict(binding=binding,step=stop,seconds=seconds+time.monotonic()-tick,examples_per_arm=sum(v['examples'] for v in seen),device=torch.cuda.get_device_name(),source_sha256=sha(d/'source.tar.xz'),state=sha(state) if mode=='fit' else None),indent=2)+'\n')
 elif mode=='check':
  assert first==steps;rows=[]
  with torch.inference_mode():
   for i in range(168):
    b,k,source_ids=sample(i+12*951,True);rr=dict(kind=k,sources=source_ids,shot=b['shot'].tolist(),read=b['read'].tolist())
    for key,w in [('parent',None),('fixed',avg[1]),('calibrated',avg[3])]:
     y=predict(b,w);rr[key]=evaluate(y,b,k)[1]
    rows.append(rr)
  result.write_text(json.dumps(dict(binding=binding,source_sha256=sha(d/'source.tar.xz'),state=sha(state),rows=rows),indent=2)+'\n')
