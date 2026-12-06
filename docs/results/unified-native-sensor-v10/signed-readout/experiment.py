"""Leave-center-out, two-sided read likelihood on new sensor patches and true point lights."""
from pathlib import Path
import hashlib,json,gzip,time
from collections import defaultdict
import numpy as np
from scipy.special import ndtr,expit
from scipy.optimize import brentq

root=Path(__file__).resolve().parent; bank=Path('.cache/unified-v10/data/paired')
cal=Path('docs/results/unified-native-sensor-v10/training-tail-calibration.json')
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
c=load(cal);idx=load(bank/'index.json');assert sha(bank/'index.json')==c['training_index']
fit={}
for name in ('positive','negative'):
    v=c[name];lo,md,hi=np.asarray(v['quantiles'])[[0,len(v['quantiles'])//2,-1]]
    width=brentq(lambda s:ndtr(-md/s)/ndtr(-lo/s)-.5,1,100)
    fit[name]=dict(scale=float(width),prior=float(v['probability']/ndtr(-lo/width)),observed_max=hi)
def posterior(z,side):
    p,s=fit[side]['prior'],fit[side]['scale']
    return expit(np.log(p/((1-p)*s))+.5*z**2*(1-s**-2))
def alternatives(raw,a,b):
    obs=raw.astype('d');pad=np.pad(obs,1,mode='reflect');s=obs.shape
    def ng(dy,dx):return pad[1+dy:1+dy+s[0],1+dx:1+dx+s[1]]
    pairs=np.stack([[ng(dy,dx),ng(-dy,-dx)] for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]])
    loc=pairs.mean(1);dark=np.median(pairs[:2].reshape(4,*s),axis=0)
    # Historical one-sided mixture, with true boundary behavior from torch reflect padding.
    old=np.where((obs<0)&(b>0),obs+posterior(np.minimum(obs,0)/np.sqrt(max(b,1e-16)),'negative')*(dark-obs),obs)
    out={'input':obs,'negative':old}
    # Compare the real center to a prediction made without using its detector code.
    median=np.median(pairs.reshape(8,*s),axis=0);var=(1+np.pi/16)*(a*np.maximum(median,0)+b+1e-12)
    zz=(obs-median)/np.sqrt(var)
    # A putative impulse must disagree with every local direction. A ramp's two
    # bounding samples protect either the top or bottom of a true contrast edge.
    vv=1.5*(a*np.maximum(loc,0)+b+1e-12)+.25*(pairs[:,0]-pairs[:,1])**2
    scores=(obs[None]-loc)/np.sqrt(vv)
    selected=np.abs(scores).argmin(0,keepdims=True)
    near=np.take_along_axis(loc,selected,axis=0)[0];z=np.take_along_axis(scores,selected,axis=0)[0]
    for scheme,est,dist in [('center_median',median,zz),('all_directions',near,z)]:
        # Positive controls cover the admitted 0–0.08 mean-radiance range.
        positive=dist>0
        w=np.where(positive,posterior(dist,'positive'),posterior(dist,'negative'))
        limit=np.where(positive,fit['positive']['observed_max'],fit['negative']['observed_max'])
        w*=((est>=0)&(est<.08)&(obs<.98)&(abs(dist)<=limit)&(b>0))
        out[scheme]=old+w*(est-old)
    return out
modes=('input','negative','center_median','all_directions');data=[]
excluded={v['shard'] for v in c['observations']}
eligible=[s for s in idx['shards'] if s['sha256'] not in excluded]
rng=np.random.default_rng(8511840)
order=rng.permutation(len(eligible))[:20]
start=time.monotonic()
for si,ix in enumerate(order):
    s=eligible[ix];p=bank/s['file'];assert sha(p)==s['sha256']
    with np.load(p) as ar:
        fields={k:ar[k] for k in ('packed','sensor_reference','sensor_mask','colors','shot','read')}
    for n in range(0,len(fields['packed']),5):
        a,b=map(float,[fields['shot'][n].item(),fields['read'][n].item()])
        sums=defaultdict(lambda:np.zeros((len(modes),4),np.float64))
        for ph,ch in enumerate(fields['colors'][n]):
            err=fields['packed'][n,ph];t=fields['sensor_reference'][n,ch,ph//2::2,ph%2::2];mask=fields['sensor_mask'][n,ch,ph//2::2,ph%2::2].astype(bool).copy()
            mask[:3]=mask[-3:]=False;mask[:,:3]=mask[:,-3:]=False
            predictions=alternatives(err,a,b)
            g=np.hypot(*np.gradient(t));unit=np.sqrt(a*np.maximum(t,0)+b+1e-12)
            for sub,sel in [('all',mask),('dark_flat',mask&(t>=0)&(t<.08)&(g<.3*unit)),('high_gradient',mask&(g>2*unit)),('bright_outliers',mask&(err-t>5*unit)),('deep_negative',mask&(err-t< -5*unit))]:
                if not sel.any():continue
                for q,k in enumerate(modes):
                    resid=(predictions[k]-t)[sel];sums[sub][q]+=np.array([np.sum(resid**2),np.sum(resid),np.count_nonzero(abs(predictions[k]-err)[sel]>1/65535),int(sel.sum())])
        data.append(dict(shard=s['sha256'],crop=n,shot=a,read=b,groups={k:v.tolist() for k,v in sums.items()}))
    if (si+1)%5==0:print('real shards',si+1,flush=True)
# Exact subpixel optical emitters and injected impulses on new Poisson exposures.
synthetic=[];axis=np.arange(72)-35.5;y,x=np.meshgrid(axis,axis,indexing='ij')
for n in range(192):
    rng=np.random.default_rng(5150307+n)
    a=np.exp(rng.uniform(np.log(.00003),np.log(.003)));b=(a*rng.uniform(.7,6))**2
    background=np.exp(rng.uniform(np.log(.0003),np.log(.04)));sigma=rng.uniform(.38,1.8)
    cx,cy=rng.uniform(-.5,.5,2);amp=np.exp(rng.uniform(np.log(.015),np.log(.75)))
    # Integrate at subpixel precision over a single detector site (packed spacing = two native sites).
    light=np.zeros_like(x)
    for ox in np.arange(-.4,.41,.2):
        for oy in np.arange(-.4,.41,.2):
            light+=np.exp(-((x*2+ox-cx)**2+(y*2+oy-cy)**2)/(2*sigma**2))/25
    target=background+amp*light
    clean=rng.poisson(target/a)*a+rng.normal(0,b**.5,target.shape)
    hot=clean.copy();mark=rng.random(target.shape)<.01
    impulse=rng.choice(c['positive']['quantiles'],target.shape)*np.sqrt(a*target+b)
    hot[mark]+=impulse[mark]
    row=dict(seed=5150307+n,shot=a,read=b,width_native=sigma,amplitude=amp,groups={})
    for raw,label,sel in ((clean,'true_light',light>.05*light.max()),(hot,'injected',mark),(clean,'clean_flat',light<.001)):
        pred=alternatives(raw,a,b)
        row['groups'][label]=[[float(np.sum((pred[k][sel]-target[sel])**2)),float(np.sum(pred[k][sel]-target[sel])),int(np.count_nonzero(abs(pred[k]-raw)[sel]>1/65535)),int(sel.sum())] for k in modes]
    synthetic.append(row)
def summarize(rows):
    names=sorted({n for v in rows for n in v['groups']});summary={}
    for n in names:
        ss=np.array([r['groups'][n] for r in rows if n in r['groups']]);pooled=ss.sum(0)
        summary[n]={k:dict(sites=int(count),rms_dn=65535*np.sqrt(sse/count),mean_dn=65535*bias/count,changed=int(changed),db_vs_negative=float(10*np.log10(pooled[1,0]/sse))) for k,(sse,bias,changed,count) in zip(modes,pooled)}
    return summary
dst=Path('docs/results/unified-native-sensor-v10/signed-readout');dst.mkdir(exist_ok=True)
p=dst/'observations.json.gz';p.write_bytes(gzip.compress(json.dumps(dict(columns=['squared_error','signed_error','changed_sites_dn16_gt_one','sites'],methods=modes,recorded=data,synthetic=synthetic),separators=(',',':')).encode(),mtime=0))
record=dict(calibration=sha(cal),index=sha(bank/'index.json'),disjoint_shards=len(order),excluded_shards=len(excluded),program=sha(Path(__file__)),observations=sha(p),seconds=time.monotonic()-start,fits=fit,measured=summarize(data),synthetic=summarize(synthetic))
(dst/'sensor.json').write_text(json.dumps(record,indent=2)+'\n')
print(record['measured']['all'],record['synthetic']['true_light'],flush=True)
