"""Fit a rank-four change in native decoder convolutions. Export merges each update."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,time,math
import numpy as np
import torch
from torch.func import functional_call
from safetensors import safe_open
from safetensors.torch import save_file
from demosaic.unified_inference import load_unified
from demosaic.precision import ieee_fp32
from demosaic.color import render
from fixed_qualitative import sha
from unified_frame_training import calibrate_adc
from photographic_material_training import photographic_materials
from photographic_phase_risk import independent_texture_risk
from coupled_sensor_training import coupled_observation
from naf_sensor_training import continuous_sensor_profile
d=Path(__file__).resolve().parent;r=d.parent;stage=r/'stage-fit'
sys.path.insert(0,str(stage));import samples
samples.n=4
# Use the exact same ordinary acquisitions/holdout split as the stage study.
code=(stage/'train.py').read_text();start=code.index('def fold(');end=code.index('def forward(')
ns={'torch':torch,'hashlib':hashlib,'samples':samples}
part=r/'material-partition';lib={'__file__':str(part/'train.py'),'__name__':'physical_sampler'}
sampler=(part/'train.py').read_text().split('capture={}')[0].replace('args=p.parse_args()','args=p.parse_args([])')
exec(compile(sampler,str(part/'train.py'),'exec'),lib);del lib['net']
ns['ns']=lib;exec(code[start:end],ns)
action=sys.argv[1];tag='circular-pupil-576';record=json.loads(Path('docs/results',tag,'checkpoint.json').read_text());ck=Path(record['archive']);model=load_unified(ck,record['checkpoint_sha256'])[0].eval().requires_grad_(False)
with safe_open(ck,'pt') as f:meta=f.metadata()
bank=r/'photographic-materials/native-bank';idx=json.loads((bank/'index.json').read_bytes());src=json.loads((bank/'sources.json').read_bytes());assert sha(bank/'sources.json')==idx['sources_sha256'] and len(src)==1024
train={};test={}
for ix,info in enumerate(src):
 h=ns['fold'](info['source_sha256']);(test if h==0 else train).setdefault(info['group'],[]).append(ix)
checked=set()
def get(i):
 sh=idx['shards'][i//16];p=bank/sh['file']
 if sh['file'] not in checked:assert sha(p)==sh['sha256'];checked.add(sh['file'])
 return np.array(np.load(p,mmap_mode='r')[i%16],dtype='int32')
def draw(i,held):
 seed=1204821+i+(8925453 if held else 0);rng=np.random.default_rng(seed);gen=torch.Generator(device='cuda').manual_seed(seed)
 # Interleave six material interventions with two photo, two camera, one flat
 # and one sharp/blurred pair per twelve updates. Exposure comes from the simulator.
 if i%2:
    j=(i//2)%6;slot=(0,1,2,4,7,5)[j] if i//12%2==0 else (2,6,0,1,7,5)[j]
    return ns['sample'](12*(105000+i//12)+slot,held)
 groups=train if not held else test;typ=('multiple','single','multiple','control')[(i//2)%4]
 a,b=[int(rng.choice(groups[g])) for g in (typ,'control')]
 scene=torch.from_numpy(np.stack([get(a),get(b)])).cuda().rot90(int(rng.integers(4)),(1,2))
 shot,read=continuous_sensor_profile(int(rng.integers(2,8)),seed,wide_read=True)
 bch=photographic_materials(scene,(384 if i%6==0 else 256),gen,(shot,read));raws=[coupled_observation(bch['detector_expectation'],bch['shot'],bch['read'],gen).clamp(-.03,1) for _ in range(2)]
 # Both independent observations use the same ADC settings across four interventions.
 repeated={k:v.repeat((2,)+(1,)*(v.ndim-1)) if torch.is_tensor(v) else v for k,v in bch.items()}
 repeated['raw']=torch.cat(raws);calibrate_adc(repeated,gen,states=8)
 return repeated,'photographic-'+typ,[src[a]['source_sha256'],src[b]['source_sha256']]
def infer(m,b):
 model.set_noise(b['shot'],b['read'])
 return functional_call(model,m,(b['raw'],None,b['colors'],b['wb'],b['matrix']),dict(lens_offsets=b['field'],prior_present=b['available'],blur_sigma=b['blur_prior'],sensor_frame=b.get('sensor_frame'),saturation_cutoff=b['saturation_cutoff']))
rank=4;gen=torch.Generator(device='cuda').manual_seed(702183)
base={k:v.detach() for k,v in model.named_parameters() if k=='backbone.m_head.weight' or k=='stem.weight' or k=='backbone.m_tail.weight' or any(k.startswith('backbone.m_'+s+'.') and '.res.' in k for s in ('up1','up2','down1'))}
left={};right={};gain={}
for k,v in base.items():
 m=v.flatten(1);left[k]=torch.nn.Parameter(torch.zeros(m.shape[0],rank,device='cuda'));right[k]=torch.nn.Parameter(torch.randn(rank,m.shape[1],generator=gen,device='cuda')/math.sqrt(m.shape[1]));gain[k]=.05
def mapped(l,h):return {k:v+(gain[k]*(l[k]@h[k])).view_as(v) for k,v in base.items()}
opt=torch.optim.AdamW([*left.values(),*right.values()],lr=.00045,weight_decay=0)
avg_l={k:p.detach().clone() for k,p in left.items()};avg_r={k:p.detach().clone() for k,p in right.items()}
n=768;block=48;mode=d/'model';mode.mkdir(exist_ok=True);state=mode/'state.pt'
binding=dict(parent=sha(ck),rank=rank,keys=list(base),updates=n,lr=.00045,operator_scale=.05,program=sha(Path(__file__)),objective=sha(Path('scripts/photographic_phase_risk.py')),material_bank=sha(bank/'index.json'),sampler=sha(stage/'train.py'),measured_sampler=sha(stage/'samples.py'),ordinary_sampler=sha(part/'train.py'),training_sources={k:len(v) for k,v in train.items()},heldout_sources={k:len(v) for k,v in test.items()},trainable_parameters=sum(p.numel() for p in [*left.values(),*right.values()]),training_source_sha256=sha(d/'source.tar.xz'))
def losses(y,b,k):
 cut=(...,slice(10,-10),slice(10,-10));t=b['target'];e=(y-t)[cut];mask=b.get('mask');terms={}
 var=b['shot'][:,None,None,None]*t.clamp_min(0)+b['read'][:,None,None,None]
 if mask is not None:
    ok=mask[cut];err=(e.square()*ok).sum((1,2,3))/ok.sum((1,2,3)).clamp_min(1)
 else:err=e.square().mean((1,2,3))
 floor=(2/65535)**2
 terms['sensor_psnr']=float((-10*(err.detach()+floor).log10()).mean())
 value=(err+floor).log().mean()
 if mask is None:
    rgb=(render(y,b['wb'],b['matrix'])-render(t,b['wb'],b['matrix']))[cut].square().mean((1,2,3));terms['display_psnr']=float((-10*(rgb.detach()+floor).log10()).mean());value=.45*value+.55*(rgb+1e-8).log().mean()
 if k.startswith('photographic-'):
    a=y.reshape(2,4,*y.shape[1:])
    scores=[independent_texture_risk(a[cut],t[:4][cut],var[:4][cut],w) for w in (64,128)]
    bias,stochastic=[torch.stack(arr).mean() for arr in zip(*scores,strict=True)]
    repeat=.5*(a[0]-a[1])[cut].square().mean((1,2,3))
    terms.update(signed_transfer_bias=float(bias.detach()),transfer_variance=float(stochastic.detach()),repeat_db=float((-10*(repeat.detach()+floor).log10()).mean()))
    # The ordinary reconstruction risk already charges the full single-read variance.
    # Supervise the signed Fourier transfer across independent noisy interventions.
    value=value+2.5*(bias+.25*stochastic)
 return value,terms
rows=[];first=0;before=0
if state.exists() and action!='bench':
 st=torch.load(state,map_location='cuda',weights_only=True);assert st['binding']==binding
 for key,cur in [('left',left),('right',right),('ema_left',avg_l),('ema_right',avg_r)]:
    for k,x in cur.items():x.data.copy_(st[key][k])
 opt.load_state_dict(st['opt']);first=st['step'];rows=st['rows'];before=st['seconds']
def export():
 with torch.no_grad():m=mapped(avg_l,avg_r)
 w=mode/f'ema-{n:06}.safetensors';p=w.with_suffix('.tmp')
 model_state={k:m.get(k,v).half().cpu().contiguous() for k,v in model.state_dict().items()}
 save_file(model_state,p,metadata={**meta,'step':str(n),'weights':'EMA','photographic_moment_parent':binding['parent'],'merged_decoder_rank':str(rank),'paired_photographic_objective':binding['objective'],'photographed_transfer':'independent-complex-64-128'});p.replace(w);return w
with ieee_fp32():
 tick=time.monotonic();goal=12 if action=='bench' else n
 for i in range(first,goal):
    b,k,ids=draw(i,False);opt.zero_grad(set_to_none=True)
    pred=infer(mapped(left,right),b);loss,stats=losses(pred,b,k);loss.backward()
    norm=torch.nn.utils.clip_grad_norm_([*left.values(),*right.values()],2,error_if_nonfinite=True);opt.param_groups[0]['lr']=.00045*(.12+.88*(1+math.cos(math.pi*i/n))/2);opt.step()
    with torch.no_grad():
     for a,v in ((avg_l,left),(avg_r,right)):torch._foreach_lerp_(list(a.values()),list(v.values()),.022)
    rows.append(dict(i=i+1,domain=k,source=ids,count=len(pred),gradient=float(norm),metrics=stats))
    if (i+1)%12==0:print(i+1,k,stats,flush=True)
    if action!='bench' and (i+1)%block==0:
     torch.cuda.synchronize();elapsed=before+time.monotonic()-tick
     t=state.with_suffix('.tmp');torch.save(dict(step=i+1,binding=binding,seconds=elapsed,rows=rows,opt=opt.state_dict(),left=left,right=right,ema_left=avg_l,ema_right=avg_r),t);t.replace(state)
 torch.cuda.synchronize();sec=before+time.monotonic()-tick;rec=dict(step=goal,seconds=sec,binding=binding,device=torch.cuda.get_device_name(),peak_gb=torch.cuda.max_memory_allocated()/1e9,examples=sum(x['count'] for x in rows)); 
 if action!='bench':rec.update(checkpoint_sha256=sha(export()),state=sha(state))
 (d/(action+'.json')).write_text(json.dumps(rec,indent=2)+'\n')
