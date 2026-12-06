"""Native windows of every registered scene for a paired review."""
import sys,json
from pathlib import Path
from PIL import Image,ImageDraw
r=Path('.cache/fixed-qualitative');refs=next((r/'references').glob('69d2*'));out=Path(__file__).parent
names=sys.argv[1:];labels=['plaque-v1-quality',*names]
cases=json.loads(Path('docs/results',names[0],'fixed-run.json').read_text())['cases']
groups={'platform-cab-plaque':[],**{p:[] for p in ['iso700','iso1600','iso2500']},'exact':[]}
for case in cases:
 s,prof,k=case.split('/');g=prof if s=='ifc' else 'exact' if s in ('bark','fur','commons-sheet') else 'platform-cab-plaque'
 refdir=refs/s/k
 if s=='cab':refnames=['iso100-ahd','jpeg-100','jpeg-6400']
 elif s=='platform':refnames=['iso100-ahd']
 elif s=='ifc' or s=='plaque':refnames=['camera-jpeg']
 else:refnames=['exact-target']
 cl=['noisy',*labels,*refnames];files=[refdir/'noisy.png',*[r/'runs'/n/case/'restored.png' for n in labels],*[refdir/(t+'.png') for t in refnames]]
 for part in (['center','stars','letter'] if s=='plaque' else ['center']):
  row=[]
  for n,file in zip(cl,files):
   if not file.exists():continue
   im=Image.open(file);w,h=min(136,im.width),min(86,im.height);x,y=(im.width-w)//2,(im.height-h)//2
   if s=='ifc' and k=='tower-sky':x,y=70,0
   if part=='stars':x,y=im.width//2-w//2,im.height//4-h//2
   if part=='letter':x,y=im.width//3-w//2,im.height*2//3-h//2
   row.append((n,im.crop((x,y,x+w,y+h))))
  groups[g].append((case+' '+part,row))
for k,rows in groups.items():
 w=max(sum(im.width+3 for n,im in row) for _,row in rows);h=sum(max(im.height for n,im in row)+32 for _,row in rows)
 img=Image.new('RGB',(w,h),'#202023');draw=ImageDraw.Draw(img);y=0
 for cap,row in rows:
  draw.text((0,y),cap,fill='white');x=0
  for n,im in row:draw.text((x,y+15),n.replace('-12000','12').replace('-16000','16').replace('-28000','28')[:22],fill='white');img.paste(im,(x,y+30));x+=im.width+3
  y+=max(im.height for _,im in row)+32
 img.save(out/('round-'+k+'.png'))
