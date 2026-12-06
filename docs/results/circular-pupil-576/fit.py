from pathlib import Path
import hashlib,json,time,sys,math,tarfile
from collections import Counter
import numpy as np,torch
from safetensors import safe_open
from safetensors.torch import save_file
from fixed_qualitative import sha
from demosaic.unified_inference import load_unified
from demosaic.precision import ieee_fp32
from demosaic.unified_gat import signed_gat
from demosaic.color import render
from paired_optical_training import optical_pair,calibrated_psf_response,optical_profile_risk
from unified_frame_training import calibrate_adc
d=Path(__file__).resolve().parent/'diffraction';d.mkdir(exist_ok=True)
phase=sys.argv[1];root=Path('docs/results/stage-mixture-288');c=json.loads((root/'checkpoint.json').read_text());ck=Path(c['archive']);m=load_unified(ck,c['checkpoint_sha256'])[0].eval().requires_grad_(False)
with safe_open(ck,'pt') as f:meta=f.metadata()
params=list(m.backbone.optical_decoder.parameters())
for p in params:p.requires_grad_(True)
bank=Path('.cache/unified-gat-v1/bank2');b=json.loads((bank/'bank.json').read_text());order=np.random.default_rng(4138702).permutation(len(b['shards']));seen=set();updates=576
binding=dict(parent=sha(ck),program=sha(Path(__file__)),simulator=sha(Path('scripts/paired_optical_training.py')),pupil=sha(Path('scripts/diffraction_training.py')),bank=sha(bank/'bank.json'),steps=updates,seed=807331,mode='Every third forward pair matches the Gaussian FWHM. Other pairs sample the finite circular pupil.',train_shards=order[:340].tolist(),test_shards=order[340:].tolist(),sigma='effective red/green/blue wavelengths 0.62/0.54/0.46 microns; FWHM-equivalent sigma of 0.437 lambda N/pitch')
def draw(i,kind,held=False):
 rng=np.random.default_rng(807331+i+(850000 if held else 0));g=torch.Generator(device='cuda').manual_seed(int(rng.integers(2**46)))
 ids=order[340:] if held else order[:340];s=b['shards'][ids[i%len(ids)]];file=bank/s['file']
 if file not in seen:assert sha(file)==s['sha256'];seen.add(file)
 data=np.load(file,mmap_mode='r');sel=rng.integers(len(data),size=2);photo=torch.from_numpy(np.array(data[sel],dtype='int32')).cuda().rot90(int(rng.integers(4)),(1,2))
 shot=float(np.exp(rng.uniform(np.log(1.2e-5),np.log(.0035))));read=float((shot*rng.uniform(.5,8))**2)
 z=optical_pair(photo,144,g,shot,read,shaded=i%4==1,shared_psf=True,pupil_model=kind);calibrate_adc(z,g,states=2)
 return z,s['sha256'],sel.tolist()
def predict(net,z):
 net.set_noise(z['shot'],z['read'])
 return net(z['raw'],None,z['colors'],z['wb'],z['matrix'],lens_offsets=z['truth_field'],blur_sigma=z['sigma'],sensor_frame=z.get('sensor_frame'),saturation_cutoff=z['saturation_cutoff'])
def evaluate(y,z):
 cut=(...,slice(12,-12),slice(12,-12));t=z['target'];e=(y-t)[cut].square().mean((1,2,3));view=(render(y,z['wb'],z['matrix'])-render(t,z['wb'],z['matrix']))[cut].square().mean((1,2,3))
 soft,sharp=t.chunk(2);yf,ys=y.chunk(2);v=(sharp-soft)[cut];diff=(ys-yf)[cut];power=v.square().mean((1,2,3));cross=(diff*v).mean((1,2,3));q=signed_gat(y,z['shot'],z['read']);shape=optical_profile_risk(q,z);phase=calibrated_psf_response(q,z)
 floor=(2/65535)**2;vi=z['shot'][:,None,None,None]*t.clamp_min(0)+z['read'][:,None,None,None]
 loss=(e+vi.mean((1,2,3))/128+floor).log().mean()+.5*(view+1e-6).log().mean()+1.5*phase+.25*shape
 return loss,dict(sensor_db=(-10*(e+floor).log10()).detach().tolist(),display_db=(-10*(view+floor).log10()).detach().tolist(),transfer=(cross/(power+floor)).detach().tolist(),power=power.detach().tolist(),shoulder=float(shape.detach()),phase=float(phase.detach()))
state=d/'state.pt';w=d/f'ema-{updates:06}.safetensors';opt=torch.optim.AdamW(params,lr=.0025,weight_decay=0);ema=[p.detach().clone() for p in params];first=0;prior=0;rows=[]
if phase in ('fit','check') and state.exists():
 st=torch.load(state,weights_only=True,map_location='cuda');assert st['binding']==binding
 for p,v in zip(params,st['params'],strict=True):p.data.copy_(v)
 ema=st['ema'];opt.load_state_dict(st['optimizer']);first=st['step'];prior=st['seconds'];rows=st['rows']
def save(i,sec):
 cuda=[p.detach().cpu() for p in params];tmp=state.with_suffix('.tmp');torch.save(dict(params=cuda,ema=[p.cpu() for p in ema],optimizer=opt.state_dict(),rows=rows,step=i,seconds=sec,binding=binding),tmp);tmp.replace(state)
with ieee_fp32():
 if phase in ('bench','fit'):
  tick=time.monotonic();count=12 if phase=='bench' else updates
  for i in range(first,count):
   z,s,ix=draw(i,'circular' if i%3!=1 else 'matched-gaussian');opt.zero_grad(set_to_none=True);y=predict(m,z);loss,metrics=evaluate(y,z);loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True)
   opt.param_groups[0]['lr']=.0003+.0022*(1+math.cos(math.pi*i/updates))/2;opt.step()
   with torch.no_grad():torch._foreach_lerp_(ema,[p.detach() for p in params],.035)
   rows.append(dict(step=i+1,source=s,indices=ix,sigma=z['sigma'][2:].tolist(),grad=float(norm),values=metrics))
   if (i+1)%12==0:print(i+1,{k:v for k,v in metrics.items() if k in ('sensor_db','transfer')},flush=True)
   if phase=='fit' and (i+1)%48==0:
    torch.cuda.synchronize();save(i+1,prior+time.monotonic()-tick)
  torch.cuda.synchronize();sec=prior+time.monotonic()-tick;receipt=dict(step=count,seconds=sec,examples=4*count,device=torch.cuda.get_device_name(),peak_gb=torch.cuda.max_memory_allocated()/1.e9,binding=binding)
  if phase=='fit':
   for p,h in zip(params,ema,strict=True):p.data.copy_(h)
   values={k:v.half().cpu().contiguous() for k,v in m.state_dict().items()};tmp=w.with_suffix('.partial')
   save_file(values,tmp,metadata={**meta,'weights':'EMA','step':str(updates),'pupil_fit_parent':sha(ck),'pupil_simulator':binding['pupil']});tmp.replace(w);receipt.update(checkpoint_sha256=sha(w),optimizer_sha256=sha(state))
  (d/(phase+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
 else:
  assert phase=='check' and first==updates
  candidate=load_unified(w,sha(w))[0].eval();original=load_unified(ck,sha(ck))[0].eval();result=[]
  with torch.inference_mode():
   for i in range(86):
    for kind in ('circular','matched-gaussian'):
     z,s,ix=draw(i,kind,held=True);a=predict(original,z);y=predict(candidate,z);n=len(y)//2;assert torch.equal(a[:n],y[:n]),(a[:n]-y[:n]).abs().max().item()
     result.append(dict(shard=s,indices=ix,kind=kind,noise=[float(z[k][0]) for k in ('shot','read')],sigma=z['sigma'][n:].tolist(),parent=evaluate(a,z)[1],candidate=evaluate(y,z)[1]))
    if i%10==0:print(i,flush=True)
  (d/'holdout.json').write_text(json.dumps(dict(rows=result,weight=sha(w),binding=binding),indent=2)+'\n')
