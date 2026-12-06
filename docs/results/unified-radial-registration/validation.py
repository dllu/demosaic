"""Evaluate full-frame CFA likelihood on color photographs with independently known radial optics."""
from pathlib import Path
import hashlib,sys,torch,time,importlib.util,json,numpy as np
from torch.nn import functional as F
from demosaic.cfa import color_indices,unpack,mosaic,pack
from demosaic.lateral_ca import RadialCA
from demosaic.bayer_geometry import tile_offsets
from demosaic.unified_inference import load_unified
from demosaic.data import camera_pair
from demosaic.ca_optics import optical_blur
from fixed_qualitative import sha
from demosaic import radial_registration as reg
r=Path('.cache/unified-v10');d=r/'registration-confirmation';d.mkdir(exist_ok=True)
cfg=json.load(open('configs/ca-corpus.json'));p=Path(cfg['manifest']);assert sha(p)==cfg['manifest_sha256'];bank=[v for v in map(json.loads,p.read_text().splitlines()) if v['split']=='val' and min(v['shape'][:2])>=896]
rng=np.random.default_rng(830187);initial=rng.choice(len(bank),30,replace=False); rng=np.random.default_rng(176321); ids=rng.choice(np.setdiff1d(np.arange(len(bank)),initial),80,replace=False);w=r/'paired-lens-remote/ema-002000.safetensors';net=load_unified(w,sha(w),'cuda')[0];torch.set_num_threads(3)
N=448;h=N;ww=N;radius=np.hypot(h,ww)/2;axis=np.linspace(0,1,33)
def make(coeff):return RadialCA(tuple(axis),*[tuple((c[0]+c[1]*axis**2)/radius) for c in coeff])
y,x=np.mgrid[0:2*h,0:2*ww];y=(y+.5)/2-.5;x=(x+.5)/2-.5
def warp(im,field):
 grids=[]
 for c in (0,1,2):
  dx,dy=field.offset(x,y,(h,ww),c,inverse=True);grids.append(np.stack(((x+dx+.5)*2/ww-1,(y+dy+.5)*2/h-1),-1))
 grid=torch.tensor(np.array(grids),device='cuda',dtype=torch.float32);return F.grid_sample(im.reshape(3,1,2*h,2*ww),grid,align_corners=False,padding_mode='border').reshape_as(im)
rows=[]
with torch.inference_mode():
 for j,ix in enumerate(ids):
  src=bank[ix];path=p.parent/src['cache'];assert sha(path)==src['cache_sha256']
  arr=np.load(path,mmap_mode='r');yy=int(rng.integers(arr.shape[0]-2*h+1));xx=int(rng.integers(arr.shape[1]-2*ww+1))
  scene=torch.tensor(np.array(arr[yy:yy+2*h,xx:xx+2*ww]),device='cuda',dtype=torch.float32).permute(2,0,1)[None]/65535
  wb=torch.tensor([[1.65,1,1.31]],device='cuda');inverse=torch.tensor([[[.81,.13,.06],[.12,.82,.06],[.03,.14,.83]]],device='cuda')
  radiance,_=camera_pair(scene*2**rng.uniform(-1,1),inverse,wb,reconstruct_highlights=True)
  sigma=torch.tensor(rng.uniform(.12,1.00,(1,3)),device='cuda',dtype=torch.float32)
  base=F.avg_pool2d(radiance,2);coeff=rng.uniform(-1,1,(2,2))*np.array([2.5,1.7]);known=coeff*rng.uniform(.90,1.1,(2,1))
  mode=['close','missing-blue','missing-red','no-table','ideal-with-biased-table'][j%5]
  if mode=='missing-blue':known[1]=0
  if mode=='missing-red':known[0]=0
  if mode=='no-table':known*=0
  if mode=='ideal-with-biased-table':coeff*=0
  truth,prior=map(make,(coeff,known));pattern=['RGGB','GBRG','BGGR','GRBG'][j%4];colors=color_indices(pattern,device='cuda')[None]
  expectation=mosaic(F.avg_pool2d(warp(optical_blur(radiance,sigma),truth),2),colors).clamp_min(0)
  shot,read=[(2.4e-5,2e-8),(.0002,4e-7),(.0012,3.2e-6)][j//5%3];seed=378440+j;g=torch.Generator(device='cuda').manual_seed(seed)
  raw=(torch.poisson(expectation/shot,generator=g)*shot+torch.randn(expectation.shape,device='cuda',generator=g)*read**.5).clamp(-.02,1)
  raw=(raw*16383).round()/16383;full=unpack(raw)[0,0].cpu();fit,desc=reg.refine_radial(full,pattern,prior,shot,read,device="cuda")
  pos=[(18,24),(h-156,ww-154),(h//2-62,26),(30,ww-152)]
  tiles=torch.cat([raw[:,:,oy//2:oy//2+64,ox//2:ox//2+64] for oy,ox in pos]);clean=torch.cat([base[...,oy:oy+128,ox:ox+128] for oy,ox in pos])
  def evaluate_field(field):
   offset=tile_offsets(tiles,pos,(h,ww),field);net.set_noise(shot,read)
   pred=net(tiles,None,colors.expand(len(pos),-1),wb.expand(len(pos),-1),inverse.inverse().expand(len(pos),-1,-1),lens_offsets=offset,blur_sigma=sigma.expand(len(pos),-1))
   delta=pred[...,16:-16,16:-16]-clean[...,16:-16,16:-16];psnr=-10*delta.square().mean((1,2,3)).clamp_min(1e-16).log10()
   field_errors=[(np.interp(axis,field.radii,getattr(field,c))-np.array(getattr(truth,c)))*radius*axis for c in ('red','blue')]
   return dict(psnr=psnr.tolist(),radial_rms=np.sqrt(np.mean(np.array(field_errors)**2,1)).tolist())
  row=dict(id=src['id'],source=sha(path),xywh=[xx,yy,2*ww,2*h],pattern=pattern,regime=mode,coeff=coeff.tolist(),prior=known.tolist(),fit=desc,noise=[shot,read],sigma=sigma.flatten().tolist(),seed=seed,roi=pos,field_scores={k:evaluate_field(f) for k,f in [('prior',prior),('measured',fit),('oracle',truth)]})
  rows.append(row);print(j,mode,desc['counts'],[(k,np.round(v['radial_rms'],2).tolist(),round(np.mean(v['psnr']),3)) for k,v in row['field_scores'].items()],flush=True)
  result=dict(manifest=sha(p),checkpoint=sha(w),implementation=sha(Path(reg.__file__)),evaluator=sha(Path(__file__)),input_crop=2*N,native_sensor_side=N,interior=16,rows=rows)
  temp=d/'synthetic-fields.tmp';temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(d/'synthetic-fields.json')
