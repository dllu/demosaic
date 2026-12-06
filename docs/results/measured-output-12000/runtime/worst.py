"""Locate large grid differences across the actual public TIFF, independent of fixed crops."""
from pathlib import Path
import json,numpy as np,tifffile,torch,heapq,gzip
from PIL import Image,ImageDraw
from fixed_qualitative import display,sha
from demosaic.inference import positions
r=Path('.cache/unified-v10');out=Path('docs/results/measured-output-12000/runtime')
models=[('512','joint-cli-timing/full-2-unified'),('896','joint-larger-tiles/full-3-896'),('1280','joint-larger-tiles/full-2-1280'),('TRT 1024','joint-hidden-engine/full-2-unified'),('Quality','joint-hidden-engine/full-3-quality')]
imgs=[tifffile.memmap(r/(n+'.tiff')) for _,n in models];meta=[json.loads((r/(n+'.json')).read_text()) for _,n in models]
assert all(m['linear_headroom']>=1 for m in meta)
h,w,_=imgs[0].shape
def top_cells(i,j):
 cells=[];size=96
 for y in range(0,h-size+1,size):
  hh=w//size*size
  diff=np.abs(imgs[i][y:y+size,:hh].astype('f')*meta[i]['linear_headroom']-imgs[j][y:y+size,:hh].astype('f')*meta[j]['linear_headroom'])
  e=np.square(diff,dtype='d').mean(2).reshape(size,-1,size).mean((0,2))**.5
  cells.extend([(v,x*size,y) for x,v in enumerate(e)])
 best=[]
 for v,x,y in sorted(cells,reverse=True):
  if all(np.hypot(x-X,y-Y)>size*3 for _,X,Y in best):best.append((v,x,y))
  if len(best)==6:break
 return best
result={};board=Image.new('RGB',(5*132,6*130),'#191b20');pen=ImageDraw.Draw(board)
for k,(v,x,y) in enumerate(top_cells(0,3)):
 key=str((x,y));vals={};imgs2=[]
 for (name,_),im,m in zip(models,imgs,meta):
  src=im[y:y+96,x:x+128].astype('f')*(m['linear_headroom']/65535)
  rgb=display(torch.from_numpy(src.transpose(2,0,1).copy()),m['raw_metadata']['white_balance'],m['raw_metadata']['camera_to_srgb'],0)
  imgs2.append(np.asarray(rgb,dtype=float));c=len(imgs2)-1;pen.text((132*c,k*130+15),name,fill='white');board.paste(rgb,(132*c,k*130+30));step=m['tile_stride'];size=m['tile']
  vals[name]=dict(distance_to_blend_edge=int(min([abs((loc+48)-v) for loc,length in ((x,w),(y,h)) for v0 in positions(length,size,step) for v in (v0,v0+size)])),display_rms_from_512=float(np.mean((imgs2[c]-imgs2[0])**2)**.5),linear_minmax=[float(src.min()),float(src.max())])
 pen.text((0,k*130),f'DSCF3842  x={x} y={y}   0 EV   RMS {v:.0f} DN16',fill='white')
 result[key]=dict(x=x,y=y,rms_dn16=v,methods=vals)
board.save(out/'full-grid-extremes.png')
(out/'full-grid-extremes.json').write_text(json.dumps(dict(source=sha(Path(__file__)),inputs={name:sha(r/(n+'-timed.json')) for name,n in models},selection='Largest 96x96 RMS deviations between default 512 and TensorRT 1024; suppress cells within 288 px of a previous selection. Boards show 128x96 native pixels at 0 EV.',crops=result),indent=2)+'\n')
print([(v['x'],v['y'],round(v['rms_dn16'],1),round(v['methods']['TRT 1024']['display_rms_from_512'],2)) for v in result.values()])
