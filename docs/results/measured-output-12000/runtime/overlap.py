"""Isolate grid boundaries on the same sensor with a centered tile as the context control."""
from pathlib import Path
import json,time,numpy as np,torch
from PIL import Image,ImageDraw
from fixed_qualitative import REGISTRY,observation,sha,display
from demosaic.inference import restore_tiled
from demosaic.naf_engine import load_naf_engine
from demosaic.restore import load_mode
from demosaic.unified_inference import detector_cutoffs,camera_prior,camera_blur
d=Path(__file__).parent;out=Path('docs/results/measured-output-12000/runtime')
j=json.loads((out.parent/'checkpoint.json').read_text());ck=Path(j['archive']);assert sha(ck)==j['checkpoint_sha256']
cfg=json.loads(REGISTRY.read_text());scene=cfg['scenes']['cab'];source=cfg['sources'][scene['input']];p=Path(source['path']);assert sha(p)==source['sha256']
raw,c,wb,mat,meta=observation(scene,p,with_metadata=True);raw=torch.as_tensor(raw);h,w=raw.shape;profile,_=camera_prior(p,raw.shape);net,state,policy=load_mode('unified',ck,sha(ck));ed=load_naf_engine(d/'tile1024',net,state,policy);net.saturation_cutoff=detector_cutoffs(meta);net.optical_sigma,_=camera_blur(p)
args=dict(wb=wb,matrix=mat,lens_profile=profile,lens_sensor_shape=raw.shape,**cfg['profiles']['iso6400'])
extreme=json.loads((out/'full-grid-extremes.json').read_text());cases=[(f'bright-{i}',z['x'],z['y']) for i,z in enumerate(extreme['crops'].values())]
cases += [(k,*v['sensor_xywh'][:2]) for k,v in scene['regions'].items()]
# Independent, prespecified sensor positions spanning the full frame, outside the top-six selection.
g=np.random.default_rng(91821);cases.extend((f'field-{i}',int(g.integers(550,w-650)),int(g.integers(550,h-650))) for i in range(12))
acc=[];board=Image.new('RGB',(4*133,6*125),'#161718');pen=ImageDraw.Draw(board);tick=time.monotonic()
for num,(name,x,y) in enumerate(cases):
    # Align the window start to the same 192-sensor-pixel Fourier sampling lattice.
    sx=max(0,min(w-1024,round((x+64-512)/192)*192))//2*2;sy=max(0,min(h-1024,round((y+48-512)/192)*192))//2*2
    local=raw[sy:sy+1024,sx:sx+1024].contiguous()
    y0,base=restore_tiled(net,local,c,roi=(x-sx,y-sy,128,96),lens_grid_origin=(sx,sy),**args,**policy)
    row=dict(case=name,roi=[x,y,128,96],centered_xy=[sx,sy],methods={});modes=[('centered',None),('64',dict(overlap=64)),('64 feather',dict(overlap=64,feather_overlap=True)),('256 feather',dict(overlap=256,feather_overlap=True))]
    for ci,(tag,opt) in enumerate(modes):
        image=y0 if opt is None else restore_tiled(net,raw,c,roi=(x,y,128,96),**args,**{**policy,**opt})[0]
        diff=(image-y0).double()*65535
        row['methods'][tag]=dict(linear_rms_dn16=float(diff.square().mean().sqrt()),p99_abs_dn16=float(diff.abs().quantile(.99)),peak_dn16=float(diff.abs().max()))
        if num<6:
            pen.text((133*ci,125*num+14),tag,fill='white');board.paste(display(image,wb,mat,-2),(133*ci,125*num+26))
    if num<6:pen.text((0,125*num),f'{name}   {x},{y}  -2 EV',fill='white')
    acc.append(row)
board.save(out/'highlight-overlap.png')
import shutil
shutil.copy2(__file__,out/'overlap.py')
(out/'highlight-overlap.json').write_text(json.dumps(dict(source=source['sha256'],program=sha(Path(__file__)),engine=ed,checkpoint=sha(ck),shot=args['shot'],read=args['read'],policy=policy,seconds=time.monotonic()-tick,board=sha(out/'highlight-overlap.png'),display_ev=-2,rows=acc),indent=2)+'\n')
for group in ('bright','field','fine'):
 print(group,[(tag,round(float(np.mean([v['methods'][tag]['linear_rms_dn16'] for v in acc if v['case'].startswith(group)])),2)) for tag,_ in modes],flush=True)
