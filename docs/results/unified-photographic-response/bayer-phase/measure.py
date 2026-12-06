"""Disjoint green samples test the two observed fundamentals and their mixed harmonics."""
from pathlib import Path
import hashlib,json,time,numpy as np
from itertools import permutations
from fixed_qualitative import sha,REGISTRY,observation
from scipy.ndimage import gaussian_filter
d=Path(__file__).resolve().parent;cfg=json.loads(REGISTRY.read_text());scene=cfg['scenes']['cab'];bind={}
def design(x,y,f):
 x0,y0=x.mean(),y.mean();phase=2*np.pi*(x[:,None]*f[None,:,0]+y[:,None]*f[None,:,1])
 return np.column_stack([np.ones_like(x),(x-x0)/24,(y-y0)/24,np.cos(phase),np.sin(phase)])
def analysis(raw,mask,freq,seed):
 # The selection uses fixed native coordinates and never observes pixel values.
 # Windows do not overlap. Each of the three fits uses distinct green photosites.
 cell=40;g=np.random.default_rng(seed);features=[]
 f,k=np.asarray(freq);fs=np.stack([f,k,f+k,f-k,2*f,2*k])
 y,x=np.indices(raw.shape)
 for oy in range(0,raw.shape[0]-cell+1,cell):
  for ox in range(0,raw.shape[1]-cell+1,cell):
   ids=np.where(mask&(x>=ox)&(x<ox+cell)&(y>=oy)&(y<oy+cell))
   yy,xx=ids;input=raw[ids];order=g.permutation(len(xx));folds=np.array_split(order,3);co=[]
   for sub in folds:
    a=design(xx[sub],yy[sub],fs);v=np.linalg.lstsq(a,input[sub],rcond=None)[0]
    co.append(v[3:9]-1j*v[9:])
   features.append(co)
 co=np.asarray(features);z1,z2,sp,sm,h1,h2=np.moveaxis(co,-1,0);sel=[(i,j,k) for i,j,k in permutations(range(3))]
 row={}
 for name,l,r,c,diff in [('sum',z1,z2,sp,False),('difference',z1,z2,sm,True),('second_1',z1,z1,h1,False),('second_2',z2,z2,h2,False)]:
  a=np.stack([l[:,i]*(r[:,j].conj() if diff else r[:,j]) for i,j,k in sel],1);b=np.stack([c[:,k] for i,j,k in sel],1)
  prod=(a*b.conj()).mean(1)
  norm=np.sqrt(np.mean(abs(a)**2)*np.mean(abs(b)**2)).clip(1e-20)
  # A random phase per spatial cell preserves measured amplitudes and all six
  # dependent permutations within that cell. This is a descriptive phase null.
  surrogate=abs((prod[None]*np.exp(2j*np.pi*g.random((4095,len(prod))))).mean(1))/norm
  z=prod.mean()/norm
  cross=np.mean([np.mean(c[:,i]*c[:,j].conj()).real for i,j,k in sel]);power=np.mean(abs(c)**2)
  row[name]=dict(real=float(z.real),imag=float(z.imag),magnitude=float(abs(z)),phase_deg=float(np.angle(z,deg=True)),null_p95=float(np.quantile(surrogate,.95)),surrogate_tail=float((1+np.sum(surrogate>=abs(z)))/4096),independent_power_fraction=float(cross/max(power,1e-20)))
 return row
basef=np.array([[.1171875,.07421875],[-.08984375,.0703125]])
results={};st=time.monotonic()
for tag in ('cab-noisy','cab-reference'):
 source=cfg['sources'][tag];p=Path(source['path']);assert sha(p)==source['sha256'];bind[tag]=sha(p)
 full,c,wb,mat=observation(scene,p);phase=c.numpy().reshape(2,2)
 for key,val in scene['regions'].items():
  x,y,w,h=val['sensor_xywh'] if tag=='cab-noisy' else val['reference_xywh'];u=np.asarray(full[y:y+h,x:x+w]);yy,xx=np.indices(u.shape);m=phase[(yy+y)%2,(xx+x)%2]==1
  freq=basef.copy();freq[1,1]=.0703125 if key.endswith('left') else .07421875
  results[tag+'/'+key]=dict(xywh=[x,y,w,h],frequencies=freq.tolist(),site_digest=hashlib.sha256(u[m].tobytes()).hexdigest(),measurement=analysis(u,m,freq,77145))
 del full
# Positive/negative controls use known freely generated frequencies independent
# of the real lens. Random spatial cell phase offsets test an incoherent sum tone.
sim=[]
for i in range(96):
 g=np.random.default_rng(189543+i);yy,xx=np.indices((160,160));freq=g.uniform(.055,.13,(2,2));freq[1,0]*=-1
 q=i%4;mask=(xx+yy)%2==q%2;angles=2*np.pi*np.einsum('...k,ik->i...',np.stack([xx,yy],-1),freq)+g.uniform(-np.pi,np.pi,(2,1,1));a,b=np.cos(angles)
 base=g.uniform(.003,.03);amp=base*g.uniform(.12,.32);shift=np.repeat(np.repeat(g.uniform(-np.pi,np.pi,(4,4)),40,0),40,1)
 scenes={'additive':base+amp*(a+b),'coupled':base+amp*(a+b-.8*a*b),'scrambled':base+amp*(a+b+.4*np.cos(angles[0]+angles[1]+shift)+.4*np.cos(angles[0]-angles[1]-shift))}
 shot=.00128;read=6.5536e-6
 for kind,truth in scenes.items():
  raw=g.poisson(truth.clip(0)/shot)*shot+g.normal(0,read**.5,truth.shape)
  sim.append(dict(kind=kind,seed=i,measure=analysis(raw,mask,freq,99416+i)))
rec=dict(source=sha(Path(__file__)),registry=sha(REGISTRY),cameras=bind,grid='16 disjoint 40x40 native windows, three independent green-site subsets per window. One constant, two slopes and six complex Fourier coefficients per subset.',captures=results,generated=sim,seconds=time.monotonic()-st)
(d/'measurements.json').write_text(json.dumps(rec)+'\n')
for k,row in results.items():print(k,[(n,round(v['magnitude'],2),round(v['surrogate_tail'],3),round(v['independent_power_fraction'],2)) for n,v in row['measurement'].items()])
for k in ('additive','coupled','scrambled'):
 print(k,[(t,round(np.mean([v['measure'][t]['surrogate_tail']<.05 for v in sim if v['kind']==k]),2)) for t in ('sum','difference')])
