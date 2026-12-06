"""Evaluate prediction from other same-color detector sites, using a disjoint phase to find matches."""
from pathlib import Path
import json,gzip,hashlib,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import uniform_filter, gaussian_filter
from scipy.signal import convolve2d
from fixed_qualitative import sha,REGISTRY,observation
from score_cab_contrast import spectra,measure

d=Path(__file__).resolve().parent
bank=d.parent/'photographic-materials/native-bank';index=json.loads((bank/'index.json').read_bytes());sources=json.loads((bank/'sources.json').read_bytes())
assert sha(bank/'sources.json')==index['sources_sha256']
def fold(s):return int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%5
def translated(a,y,x):
    return np.roll(a,(y,x),axis=(0,1))
def recurrence(guide,observed,shot,read):
    # Discovery uses only the other green phase. Every candidate displacement excludes zero.
    # Only the central 160 native pixels are scored, safely within the support of all shifts.
    sigma=shot*np.maximum(uniform_filter(guide,11),0)+read+1e-11
    g=(guide-uniform_filter(guide,15))/np.sqrt(sigma)
    options=[]
    valid=np.s_[16:-16,16:-16]
    for y in range(0,13):
        for x in range(-12,13):
            if y==0 and x<=0 or not 4<=x*x+y*y<=144:continue
            shift=translated(g,y,x)
            distance=np.mean((g[valid]-shift[valid])**2)
            options.append((distance,y,x))
    winners=sorted(options)[:8];shifts=[shift for _,y,x in winners for shift in [(y,x),(-y,-x)]]
    vals=np.stack([translated(observed,*s)for s in shifts]);cost=np.stack([uniform_filter((g-translated(g,*s))**2,9) for s in shifts])
    # Normalize by the expected standard deviation of a difference of independent squared contrasts.
    weights=np.exp(-np.maximum(cost-cost.min(0),0)/(8**.5/9))
    global_estimate=vals.mean(0);local=np.sum(vals*weights,axis=0)/weights.sum(0)
    neighbors=np.mean([translated(observed,*s) for s in [(1,0),(-1,0),(0,-1),(0,1)]],0)
    return {'neighbor':neighbors,'global':global_estimate,'local':local}
def calc(raw,truth,sites,shot,read):
    pred={};metrics={};halo=20
    for a,b in [(sites[0],sites[1]),(sites[1],sites[0])]:
        g=raw[a[0]::2,a[1]::2];t=raw[b[0]::2,b[1]::2];v=recurrence(g,t,shot,read)
        for k,x in v.items():pred.setdefault(k,[]).append((b,x))
    for k,v in pred.items():
        errors=[];clean=[]
        for b,x in v:
            step=(slice(halo,-halo),slice(halo,-halo));obs=raw[b[0]::2,b[1]::2];errors.append(np.mean((x[step]-obs[step])**2))
            if truth is not None:clean.append(np.mean((x[step]-truth[b[0]::2,b[1]::2][step])**2))
        metrics[k]=dict(heldout_mse=float(np.mean(errors)))
        if clean:metrics[k]['clean_mse']=float(np.mean(clean))
    return pred,metrics
def photo(i):
    s=sources[i];sh=index['shards'][i//16];f=bank/sh['file'];v=np.load(f,mmap_mode='r')[i%16]
    rng=np.random.default_rng(6206053+i);ox,oy=rng.integers(0,289,2);linear=v[oy:oy+480,ox:ox+480].astype('float32')/65535
    mix=rng.dirichlet([1.2,10,1.1]);z=(linear@mix).reshape(240,2,240,2).mean((1,3))
    level=np.exp(rng.uniform(np.log(.005),np.log(.07)));z=gaussian_filter(z,.6)*level/max(float(z.mean()),.002)
    shot,read=.00128,6.5536e-6;raw=rng.poisson(z/shot)*shot+rng.normal(0,read**.5,z.shape);raw=raw.clip(-.03,1)
    _,m=calc(raw,z,[(0,1),(1,0)],shot,read)
    return dict(source=s['source_sha256'],group=s['group'],index=i,shard=sh['sha256'],xy=[int(ox),int(oy)],level=float(level),metrics=m)
def real():
    cfg=json.loads(REGISTRY.read_bytes());scene=cfg['scenes']['cab'];src=cfg['sources'][scene['input']];source=Path(src['path']);assert sha(source)==src['sha256']
    pack=Path('docs/results/spectral-ca-detail-v1/cab-observations.npz');assert sha(pack)==json.loads(pack.with_suffix('.json').read_bytes())['bundle_sha256'];obs=np.load(pack)
    raw,colors,*_=observation(scene,source);colors=colors.numpy().reshape(2,2);out={}
    for region,reg in scene['regions'].items():
        x,y,w,h=reg['sensor_xywh'];assert (w,h)==(160,160);x0,y0=x-40,y-40
        a=np.asarray(raw[y0:y+h+40,x0:x+w+40]);sites=[(iy,ix) for iy in range(2)for ix in range(2)if colors[(iy+y0)%2,(ix+x0)%2]==1]
        f=[(.1171875,.07421875),(-.08984375,.0703125 if region.endswith('left')else .07421875)]
        ref=[spectra(obs[region+'_reference_rgb'],q) for q in f];noisy=[spectra(obs[region+'_noisy_rgb'],q)for q in f];shift,_=measure(ref,noisy,noisy)
        for profile in scene['profiles']:
            noise=cfg['profiles'][profile];pred,metrics=calc(a,None,sites,float(noise['shot']),float(noise['read']))
            for k,p in pred.items():
                z=np.zeros_like(a);mask=np.zeros_like(z)
                for b,val in p:z[b[0]::2,b[1]::2]=val;mask[b[0]::2,b[1]::2]=1
                kernel=np.array([[0,1,0],[1,4,1],[0,1,0]],float)
                z=(convolve2d(z,kernel,'same')/convolve2d(mask,kernel,'same'))[40:-40,40:-40]
                _,ms=measure(ref,noisy,[spectra(z,q)for q in f],shift);metrics[k]['contrast']=[e['coherent_relative_contrast']for e in ms]
                np.save(d/(profile+'-'+region+'-'+k+'.npy'),z.astype('float32'))
            out[profile+'/'+region]=dict(source=src['sha256'],xywh=reg['sensor_xywh'],shot=noise['shot'],read=noise['read'],registered_reference=sha(pack),metrics=metrics)
    return out
if __name__=='__main__':
    start=time.monotonic();rng=np.random.default_rng(172950)
    ids=[]
    for k in ['multiple','single','control']:
        group=[i for i,v in enumerate(sources)if v['group']==k and fold(v['source_sha256'])==0]
        ids+=list(rng.choice(group,size=min(32,len(group)),replace=False))
    for i in {int(k)//16 for k in ids}:
        shard=index['shards'][i];assert sha(bank/shard['file'])==shard['sha256']
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(photo,map(int,ids),chunksize=3))
    real_values=real()
    result=dict(program=sha(Path(__file__)),sources_index=sha(bank/'index.json'),registry=sha(REGISTRY),photo=rows,real=real_values,seconds=time.monotonic()-start)
    (d/'result.json').write_text(json.dumps(result,indent=2)+'\n')
