"""Transfer a donor's convolutional response to electronic noise while preserving scene increments."""
from pathlib import Path
import json,time,sys,math,tarfile,hashlib
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from demosaic.precision import ieee_fp32
from fixed_qualitative import sha
d=Path(__file__).resolve().parent
r=d.parent
reader=r/'texture-transfer/fit.py'
ns={'__file__':str(reader),'__name__':'independent_photographic_sampler'}
exec(reader.read_text().split('def infer(')[0],ns)
model=ns['model']
def weight(name):
    p=Path('docs/results')/name/'checkpoint.json'
    rec=json.loads(p.read_bytes());f=Path(rec['archive']);assert sha(f)==rec['checkpoint_sha256'];return f
parent=weight('circular-pupil-576');base=weight('partition-control-384');donor=weight('photographic-phase-1152')
# The contracted first-scale convolutions carried the largest camera/texture tradeoff
# in the existing single-stage ablation. Leave the decoder and optics untouched.
layers={k:m for k,m in model.named_modules() if isinstance(m,torch.nn.Conv2d) and (k in ('stem','backbone.m_head') or k.startswith('backbone.m_down1.') and '.res.' in k)}
assert len(layers)==10
mode=sys.argv[1];steps=96;limit=4 if mode=='bench' else steps
binding=dict(parent=sha(parent),donor=sha(donor),donor_parent=sha(base),program=sha(Path(__file__)),source=sha(d/'source.tar.xz'),sampler=sha(reader),bank=sha(r/'photographic-materials/native-bank/index.json'),layers=list(layers),steps=steps,window_sites=384,seed=527311,relative_structure=1.,ridge=.04)
state=d/'state.pt';rows=[];acc={};before=0
if mode=='fit' and state.exists():
    st=torch.load(state,map_location='cpu',weights_only=True)
    assert st['binding']==binding;rows=st['rows'];acc=st['statistics'];before=st['seconds']
def save_state(sec):
    tmp=state.with_suffix('.tmp')
    torch.save(dict(binding=binding,rows=rows,statistics=acc,seconds=sec),tmp);tmp.replace(state)
def forward(z):
    model.set_noise(z['shot'],z['read'])
    return model(z['raw'],None,z['colors'],z['wb'],z['matrix'],lens_offsets=z['field'],prior_present=z['available'],blur_sigma=z['blur_prior'],sensor_frame=z['sensor_frame'],saturation_cutoff=z['saturation_cutoff'])
def observations(layer,x,seed):
    # Matched positions across both independent readings and all four physical states.
    k=layer.kernel_size[0];b,c,h,w=x.shape
    rng=torch.Generator(device=x.device).manual_seed(seed)
    yy=torch.randint(8,h-k-7,(384,),device=x.device,generator=rng)
    xx=torch.randint(8,w-k-7,(384,),device=x.device,generator=rng)
    patches=x.unfold(2,k,1).unfold(3,k,1)[:,:,yy,xx].permute(0,2,1,3,4).reshape(2,4,384,c*k*k).float()
    reads=(patches[0]-patches[1]).flatten(0,1)
    # Coupled photons isolate the moving material from the stationary background,
    # and independence across the two reads removes residual shot variance in expectation.
    a,b=(patches[:,1::2]-patches[:,::2]).flatten(1,2)
    cross=a.T@b;noise=.5*(reads.T@reads)/len(reads)
    structure=.5*(cross+cross.T)/len(a)
    return noise.cpu().double(),structure.cpu().double()
with ieee_fp32(),torch.inference_mode():
    tick=time.monotonic()
    for i in range(len(rows),limit):
        z,kind,ids=ns['draw'](2*(binding['seed']+i),False);hits=set();handles=[]
        for j,(key,layer) in enumerate(layers.items()):
            def collect(m,args,k=key,s=651622+i*16+j):
                a,b=observations(m,args[0],s)
                if k in hits:raise ValueError(k)
                hits.add(k)
                if k not in acc:acc[k]=[a,b]
                else:acc[k][0]+=a;acc[k][1]+=b
            handles.append(layer.register_forward_pre_hook(collect))
        try:forward(z)
        finally:
            for hook in handles:hook.remove()
        assert hits==set(layers);rows.append(dict(step=i+1,kind=kind,sources=ids,shot=float(z['shot'][0]),read=float(z['read'][0])))
        if mode=='fit' and (i+1)%8==0:
            torch.cuda.synchronize();save_state(before+time.monotonic()-tick);print(i+1,flush=True)
    torch.cuda.synchronize();collection=before+time.monotonic()-tick
    rec=dict(binding=binding,seconds=collection,examples=8*limit,acquisitions=limit,device=torch.cuda.get_device_name(),peak_gb=torch.cuda.max_memory_allocated()/1e9)
    if mode=='bench':
        (d/'bench.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec['seconds'],rec['peak_gb']);sys.exit()
    tick=time.monotonic();weights=load_file(str(parent));plain=dict(weights);a=load_file(str(base));b=load_file(str(donor));diag={}
    for key,(n,s) in acc.items():
        w=key+'.weight';delta=(b[w].double()-a[w].double()).flatten(1)
        # Repeated exposures identify the noise covariance. Clip only negative
        # eigenvalues of the unbiased cross-read signal estimate before fitting.
        ev,u=torch.linalg.eigh(s);nsum=n.diag().sum();ssum=ev.clamp_min(0).sum()
        assert nsum>0 and ssum>0
        noise=n/nsum;signal=(u*(ev.clamp_min(0)/ssum))@u.T
        # The two trace-normalized expectations contribute equally to risk.
        # Shrink directions absent from both calibrations toward the parent.
        c=noise+signal+binding['ridge']*torch.eye(len(n),dtype=n.dtype)/len(n)
        projected=torch.linalg.solve(c,(delta@noise).T).T
        def power(v,h):return float(((v@h)*v).sum().clamp_min(1e-45))
        gain=math.sqrt(power(projected,noise)/power(delta,noise))
        diag[key]=dict(noise_rms_ratio=gain,structure_rms_ratio=math.sqrt(power(projected,signal)/power(delta,signal)),negative_cross_trace=float(ev.clamp_max(0).abs().sum()/ssum),conditioning=float(torch.linalg.cond(c)),noise_trace=float(nsum),signal_trace=float(ssum))
        plain[w]=(weights[w].double()+gain*delta.view_as(weights[w])).half().contiguous()
        weights[w]=(weights[w].double()+projected.reshape_as(weights[w])).half().contiguous()
    with safe_open(parent,framework='pt') as f:meta=f.metadata()
    def export(name,params):
        path=d/(name+'.safetensors');tmp=path.with_suffix('.tmp')
        save_file(params,tmp,metadata={**meta,'step':'0','weights':'EMA donor initialization','calibrated_acquisitions':str(steps),'weight_origin':'analytic noise projection of EMA convolution differences','noise_covariance_parent':binding['parent'],'noise_covariance_donor':binding['donor'],'noise_covariance_recipe':binding['program'],'noise_covariance_control':name});tmp.replace(path);return sha(path)
    rec.update(checkpoint_sha256=export('noise-projection',weights),scalar_sha256=export('noise-matched-scalar',plain),state=sha(state),layers=diag,solve_seconds=time.monotonic()-tick)
    rec['seconds']+=rec['solve_seconds'];(d/'fit.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec['checkpoint_sha256'],flush=True)
