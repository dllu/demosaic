"""Test a prespecified aperture-conditioned change of backbone weights on unseen photographs."""
from pathlib import Path
import gzip,hashlib,json,math,sys
import torch,numpy as np
from fixed_qualitative import sha
from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified
from paired_optical_training import optical_pair
from unified_frame_training import calibrate_adc
from demosaic.color import render

d=Path(__file__).resolve().parent;out=Path("docs/results/unified-compact-readout-controls/optics-transfer");root=out.parent.parent
study=json.loads((out/'rank-spectrum.json').read_bytes())
base=json.loads((root/'circular-pupil-576/checkpoint.json').read_bytes())
cfg=json.loads(Path('configs/ca-corpus.json').read_bytes());manifest=Path(cfg['manifest']);bank=Path('.cache/unified-gat-v1/bank2/bank.json')
assert sha(manifest)==cfg['manifest_sha256']==json.loads(bank.read_bytes())['manifest_sha256']
items=[json.loads(x) for x in manifest.open()];train={r['id']for r in items if r['split']=='train'};train_sha={r['cache_sha256']for r in items if r['split']=='train'}
material=Path('.cache/unified-v10/photographic-materials/native-bank/sources.json');train.update(r['id']for r in json.loads(material.read_bytes()))
lookup={r['id']:r for r in items if r['split']=='val' and r['id']not in train and r['cache_sha256']not in train_sha}
excluded=np.random.default_rng(640981).choice(sorted(lookup),size=96,replace=False)
rng=np.random.default_rng(592681);sample=rng.choice(sorted(set(lookup)-set(excluded)),size=56,replace=False)
model=load_unified(base['archive'],base['checkpoint_sha256'])[0].eval()
from safetensors.torch import load_file
orig={k:v.to('cuda',torch.float32)for k,v in load_file(base['archive']).items()}
updates={}
for rank in (4,16):
    w=d/f'cfa-rank-{rank}.safetensors';assert sha(w)==study['levels'][str(rank)]['weight']
    updates[rank]={k:x.to('cuda',torch.float32)-orig[k] for k,x in load_file(w).items()}
full=json.loads((root/'cfa-joint-6000/checkpoint.json').read_bytes());assert sha(Path(full['archive']))==study['models'][1]
updates['full']={k:v.to('cuda',torch.float32)-orig[k] for k,v in load_file(full['archive']).items()}
dest=model.state_dict()
def reset(group,g):
    for k,b in orig.items():
        if g==0:dest[k].copy_(b)
        else:torch.add(b,updates[group][k],alpha=g,out=dest[k])
def predict(z,i):
    one={k:v[i:i+1]for k,v in z.items()if torch.is_tensor(v)and v.ndim and len(v)==2}
    model.set_noise(one['shot'],one['read'])
    return model(one['raw'],None,one['colors'],one['wb'],one['matrix'],lens_offsets=one['truth_field'],blur_sigma=one['sigma'],sensor_frame=one['sensor_frame'],saturation_cutoff=one['saturation_cutoff'])
def metric(y,z,i):
    target=z['target'][i:i+1];crop=(...,slice(12,-12),slice(12,-12))
    yview=render(y,z['wb'][i:i+1],z['matrix'][i:i+1]);tview=render(target,z['wb'][i:i+1],z['matrix'][i:i+1])
    return dict(sensor_psnr=float(-10*torch.log10((y-target)[crop].square().mean()+1e-12)),display_psnr=float(-10*torch.log10((yview-tview)[crop].square().mean()+1e-12)))
rows=[]
with torch.inference_mode(),ieee_fp32():
 for pos,identifier in enumerate(sample):
    row=lookup[identifier];p=manifest.parent/row['cache'];assert sha(p)==row['cache_sha256'];im=np.load(p,mmap_mode='r')
    side=min(300,*im.shape[:2]);y,x=[int(rng.integers(k-side+1))for k in im.shape[:2]]
    rgb=torch.from_numpy(np.array(im[y:y+side,x:x+side],dtype='int32')).cuda()[None]
    seed=int(rng.integers(2**45));gen=torch.Generator(device='cuda').manual_seed(seed);shot=float(np.exp(rng.uniform(np.log(1.2e-5),np.log(.0035))));read=float((shot*rng.uniform(.5,8))**2)
    family=('circular','matched-gaussian')[pos%2];z=optical_pair(rgb,128,gen,shot,read,shaded=pos%4==1,shared_psf=True,pupil_model=family);calibrate_adc(z,gen,states=2)
    for i in (0,1):
        sigma=float(z['sigma'][i,1]);alpha=1-math.exp(-.5*(math.pi*sigma)**2);reset(4,0)
        parent=predict(z,i);v={'parent':metric(parent,z,i)}
        for group in (4,16,'full'):
            for gated,g in [('conditioned',alpha),('unconditional',1.)]:
                if g==0:v[f'{group}-{gated}']=dict(v['parent']);continue
                reset(group,g);v[f'{group}-{gated}']=metric(predict(z,i),z,i)
        rows.append(dict(id=identifier,source=row['cache_sha256'],crop=[x,y,side,side],seed=seed,pupil=family,target=['soft','sharp'][i],shot=shot,read=read,sigma=sigma,alpha=alpha,scores=v))
    if (pos+1)%8==0:print(pos+1,flush=True)
dest=out/'rank-validation-rows.json.gz';dest.write_bytes(gzip.compress(json.dumps(rows).encode(),mtime=0));stats={}
for target in ('soft','sharp'):
    group=[r for r in rows if r['target']==target];ids=rng.integers(0,len(group),(16000,len(group)));stats[target]={}
    for name in group[0]['scores']:
        a={}
        for metric in ('sensor_psnr','display_psnr'):
            v=np.array([r['scores'][name][metric]-r['scores']['parent'][metric]for r in group]);a[metric]=dict(mean=float(v.mean()),ci95=np.quantile(v[ids].mean(1),[.025,.975]).tolist(),wins=int((v>0).sum()))
        stats[target][name]=a
(out/'rank-validation.json').write_text(json.dumps(dict(program=sha(Path(__file__)),weights=sha(out/'rank-spectrum.json'),rows=sha(dest),manifest=sha(manifest),training_bank=sha(bank),material_training=sha(material),sources=56,training_overlap=0,prior='One minus Gaussian amplitude MTF at sensor Nyquist evaluated at the known green PSF sigma. Zero width or no calibrated width gives the parent exactly.',summary=stats),indent=2)+'\n')
