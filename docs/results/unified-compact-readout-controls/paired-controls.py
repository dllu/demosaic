"""Resample complete held-out surfaces when comparing leakage and noise."""
from pathlib import Path
import json
import numpy as np
from fixed_qualitative import sha

d=Path(__file__).resolve().parent
inputs={name:d/(name+'.json')for name in ('crossing','boundary','flat')}
data={name:json.loads(p.read_bytes())for name,p in inputs.items()}
rng=np.random.default_rng(210870)
samples=rng.integers(0,96,(12000,96))
out={}
for test,rec in data.items():
    rows=rec['rows'];assert len(rows)==96
    out[test]={}
    for candidate in ('channel-student-512','cfa-joint-6000'):
        out[test][candidate]={}
        for baseline in ('Quality','circular-pupil-576'):
            metrics={}
            keys=('intact','outside-6-12','outside-12-24')if test!='flat' else ('green_highpass_rms_dn16','chroma_highpass_rms_dn16')
            for metric in keys:
                def values(n):
                    if test=='flat':return np.array([r['models'][n][metric]for r in rows])
                    return 100*np.array([r['methods'][n][metric]['signed_transfer']for r in rows])
                x,y=values(candidate),values(baseline);diff=x-y
                z=dict(mean=float(diff.mean()),paired95=np.quantile(diff[samples].mean(1),[.025,.975]).tolist())
                if test!='flat':
                    resampled=np.quantile(abs(x[samples]),.95,axis=1)-np.quantile(abs(y[samples]),.95,axis=1)
                    z['p95_absolute_difference']=float(np.quantile(abs(x),.95)-np.quantile(abs(y),.95))
                    z['p95_paired95']=np.quantile(resampled,[.025,.975]).tolist()
                metrics[metric]=z
            out[test][candidate][baseline]=metrics
(d/'paired-controls.json').write_text(json.dumps(dict(sources={n:sha(p)for n,p in inputs.items()},program=sha(Path(__file__)),units='Percentage points for wire modulation, DN16 for flat RMS',rows=out),indent=2)+'\n')
