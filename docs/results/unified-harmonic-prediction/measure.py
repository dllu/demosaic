"""Can mixed harmonics predict the weak wire on independently withheld green sites?"""
from pathlib import Path
import gzip,hashlib,json,os,time
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from fixed_qualitative import REGISTRY,sha,observation

root=Path(__file__).resolve().parent
Y,X=np.indices((160,160));cell=40
def fit_windows(image,green,frequencies,seed,clean=None):
    f,g=frequencies;tones=np.stack([f,g,f+g,f-g,2*f,2*g])
    phase=2*np.pi*(X[...,None]*tones[:,0]+Y[...,None]*tones[:,1])
    design=np.concatenate((np.ones((*image.shape,1)),((X%cell-19.5)/20)[...,None],((Y%cell-19.5)/20)[...,None],np.cos(phase),np.sin(phase)),axis=2)
    rng=np.random.default_rng(seed);rows=[];truth=[]
    for y in range(0,160,cell):
        for x in range(0,160,cell):
            idx=(slice(y,y+cell),slice(x,x+cell));mask=green[idx];A=design[idx][mask];v=image[idx][mask];loc=[]
            for ids in np.array_split(rng.permutation(len(v)),3):
                coef=np.linalg.lstsq(A[ids],v[ids],rcond=None)[0];loc.append(coef[3:9]-1j*coef[9:])
            rows.append(loc)
            if clean is not None:
                c=np.linalg.lstsq(A,clean[idx][mask],rcond=None)[0];truth.append(c[3:9]-1j*c[9:])
    return np.array(rows),np.array(truth) if truth else None

def predict(co,truth=None,return_estimates=False):
    # A fits input features. On another set of cells, B calibrates weights.
    # C is used only for evaluation. Every method sees the same A and B sites.
    val=co[:,2,1];signal=co[:,0];x,y=np.indices((4,4)).reshape(2,-1)
    label=2*(x%2)+(y%2);out={k:np.empty(16,dtype=complex) for k in ['direct','neighbor','mixed']}
    for fold in range(4):
        train=label!=fold;test=~train
        sv=signal[:,0];noise=np.mean(abs(co[train,0,0]-co[train,1,0])**2)/2
        norm=sv/(abs(sv)**2+noise+1e-18)**.5
        plus=signal[:,2]*norm.conj();minus=signal[:,3].conj()*norm
        # Excluding the current cell prevents a target from contributing to its own neighborhood.
        dist=(x[:,None]-x)**2+(y[:,None]-y)**2
        weights=np.exp(-dist/3)*train[None,:]*(dist>0)
        neighbor=(weights@signal[:,1])/weights.sum(1)
        for name,fs in [('direct',[signal[:,1]]),('neighbor',[signal[:,1],neighbor]),('mixed',[signal[:,1],neighbor,plus,minus])]:
            features=np.stack(fs,axis=1);v=features[train];n=len(v);target=co[train,1,1]
            # Four additional observations' worth of shrinkage toward the direct estimate.
            gram=(v.conj().T@v).real
            diag=np.maximum(gram.diagonal()/n,1e-18)
            ridge=4*np.diag(diag)
            prior=np.zeros(len(fs));prior[0]=1
            coeff=np.linalg.solve(gram+ridge,(v.conj().T@target).real+ridge@prior)
            out[name][test]=features[test]@coeff
    if return_estimates:return out
    metrics={}
    for k,v in out.items():
        e=abs(v-val)**2
        metrics[k]=dict(withheld_mse=float(e.mean()),signal_power=float(abs(v@val.conj())/len(v)))
        if truth is not None:
            t=truth[:,1]
            metrics[k].update(clean_mse=float(np.mean(abs(v-t)**2)),signed_transfer=float((v*t.conj()).real.mean()/(abs(t)**2).mean().clip(1e-20)))
    return metrics
def simulated(i,predictor=predict):
    rng=np.random.default_rng(56920262+i);f=rng.uniform(.055,.135,(2,2));f[1,0]*=-1
    exposure=rng.uniform(.005,.024);amp=exposure*rng.uniform(.13,.30)
    bend=zoom(rng.normal(0,.25,(2,4,4)),(1,40,40),order=1)
    phase=2*np.pi*(X*f[:,0,None,None]+Y*f[:,1,None,None])+rng.uniform(-np.pi,np.pi,(2,1,1))+bend
    a,b=np.cos(phase);weak=rng.uniform(.4,.85)
    q=rng.uniform(-np.pi,np.pi,(2,1,1))+zoom(rng.normal(0,2.5,(2,4,4)),(1,40,40),order=1)
    cutoff=(X-Y*rng.uniform(-.25,.25))<rng.uniform(65,94)
    osc=phase[0]+phase[1];neg=phase[0]-phase[1]
    rand=(np.cos(osc+q[0])+np.cos(neg+q[1]))/2
    modes={'independent':a+weak*b,'dark crossing':a+weak*b-.85*weak*a*b,'bright crossing':a+weak*b+.85*weak*a*b,'unrelated sidebands':a+weak*b+.85*weak*rand,'interrupted dark crossing':a+cutoff*(weak*b-.85*weak*a*b),'single orientation':a}
    mask=((X+Y)%2)==i%2;outputs={}
    for name,v in modes.items():
        truth=gaussian_filter(exposure+amp*v,.7);raw=rng.poisson(truth/.00128)*.00128+rng.normal(0,6.5536e-6**.5,truth.shape)
        models,gt=fit_windows(raw,mask,f,898124+i,truth);results=predictor(models,gt)
        if name=='single orientation' and predictor is predict:
            for z in results.values():z.pop('signed_transfer')
        outputs[name]=results
    return outputs
def real(predictor=predict):
    cfg=json.loads(REGISTRY.read_bytes());s=cfg['scenes']['cab'];out={}
    for tag in ['cab-noisy','cab-reference']:
        source=cfg['sources'][tag];p=Path(source['path']);assert sha(p)==source['sha256']
        full,col,*_=observation(s,p);c=col.numpy().reshape(2,2)
        for key,v in s['regions'].items():
            x,y,w,h=v['sensor_xywh' if tag=='cab-noisy' else 'reference_xywh'];assert (w,h)==(160,160)
            green=c[(Y+y)%2,(X+x)%2]==1;raw=np.asarray(full[y:y+h,x:x+w]);f=np.array([[.1171875,.07421875],[-.08984375,.0703125 if key.endswith('left') else .07421875]])
            # Repeated partitions quantify sensitivity to which sensor sites were withheld.
            out[tag+'/'+key]=dict(xywh=[x,y,w,h],sha256=source['sha256'],frequencies=f.tolist(),rows=[predictor(fit_windows(raw,green,f,461931+a)[0]) for a in range(32)])
    return out
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    tick=time.monotonic()
    with ProcessPoolExecutor(max_workers=5) as pool:sim=list(pool.map(simulated,range(96),chunksize=3))
    sources=real()
    (root/'rows.json.gz').write_bytes(gzip.compress(json.dumps(dict(sim=sim,real=sources),separators=(',',':')).encode(),mtime=0))
    print('complete',len(sim),len(sources),time.monotonic()-tick,flush=True)
