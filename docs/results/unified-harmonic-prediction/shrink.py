"""Fit reliability of the mixed-harmonic increment strictly on other synthetic acquisitions."""
from pathlib import Path
import gzip,json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import lsq_linear
from measure import real,simulated,predict
def features(c,truth=None):
    x,y=np.indices((4,4)).reshape(2,-1);label=2*(x%2)+(y%2);rel=np.empty(16)
    for fold in range(4):
        u=c[label!=fold]
        # Three independent green groups on other cells measure phase coupling.
        first=u[:,0,0];second=u[:,1,1]
        p=first*second;q=u[:,2,2];r=first*second.conj();s=u[:,2,3]
        def biphase(a,b):
            return float((a@b.conj()).real/(np.linalg.norm(a)*np.linalg.norm(b)+1e-18))
        rel[label==fold]=((biphase(p,q)+biphase(r,s))/2)**2
    pred=predict(c,truth,True);base=pred['neighbor'];step=pred['mixed']-base
    return base,step,rel,c[:,2,1],None if truth is None else truth[:,1]
def sample(i):return simulated(i,features)
def obj(e):
    base,step,rel,val,truth=e
    sigma=np.mean(abs(base-val)**2)**.5+1e-9
    a=np.stack([step*(1-rel),step*rel],axis=1)/sigma;b=(truth-base)/sigma
    return np.vstack((a.real,a.imag)),np.r_[b.real,b.imag]
def score(e,t):
    base,step,rel,val,truth=e;weight=(1-rel)*t[0]+rel*t[1]
    out={}
    for label,y in [('direct_and_context',base),('unconstrained',base+step),('trained_shrinkage',base+step*weight)]:
        out[label]={'withheld_mse':float(np.mean(abs(y-val)**2))}
        if truth is not None:out[label].update(clean_mse=float(np.mean(abs(y-truth)**2)))
    out['mean_weight']=float(weight.mean())
    return out
if __name__=='__main__':
    tick=time.monotonic();d=Path(__file__).parent
    with ProcessPoolExecutor(5) as pool:
        train=list(pool.map(sample,range(10000,10096),chunksize=3));test=list(pool.map(sample,range(20000,20096),chunksize=3))
    mats=[obj(e) for s in train for e in s.values()];a,b=map(np.concatenate,zip(*mats));fit=lsq_linear(a,b,bounds=(0,1),tol=1e-12)
    g=fit.x.clip(0,1);print('trained endpoints',g,flush=True)
    rows=[{k:score(e,g) for k,e in s.items()} for s in test]
    rep=real(lambda co:score(features(co),g))
    (d/'shrink.json.gz').write_bytes(gzip.compress(json.dumps(dict(sim=rows,real=rep,weight=g.tolist(),training_seed_indices=[10000,10095],validation_seed_indices=[20000,20095],objective='per-acquisition RAW withheld MSE scale; clean simulated target for fitting two scalar coefficients',seconds=time.monotonic()-tick)).encode(),mtime=0))
