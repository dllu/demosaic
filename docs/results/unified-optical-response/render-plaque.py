from pathlib import Path
from PIL import Image,ImageDraw
import hashlib,json
r=Path('.cache/unified-v10');d=r/'spatial-psf';refs=Path('.cache/fixed-qualitative/references/69d2e41327c982bf58735439b22141e0acf32b9082f735837440d18c5212eccc');case='plaque/plaque-fit/celebration';folder=Path('docs/results/unified-optical-response');folder.mkdir(exist_ok=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
entries=[('8k parent',r/'blur-prior-sensitivity/continuous8k_0.png'),('PSF calibration',r/'calibrated-psf-channels/plaque/calibrated_0.png'),('Gated 1x',d/'plaque/support-1_0.png'),('Gated 4x',d/'plaque/support-4_0.png'),('Unified V7',r/'blur-prior-sensitivity/v7_0.png'),('Camera JPEG',refs/'plaque/celebration/camera-jpeg.png')]
bounds={'Stars, rim and date':(165,24,311,107),'Gold lettering':(109,112,255,176),'Wreath and small shield':(20,115,166,201)}
w=146;board=Image.new('RGB',(len(entries)*(w+3)-3,sum(b[3]-b[1]+23 for b in bounds.values())+23),'#171819');draw=ImageDraw.Draw(board);y=3
for i,(n,p) in enumerate(entries):draw.text((i*(w+3),y),n,fill='white')
y+=18
for n,b in bounds.items():
 draw.text((1,y),n,fill='white');y+=19
 for i,(_,p) in enumerate(entries):board.paste(Image.open(p).crop(b),(i*(w+3),y))
 y+=b[3]-b[1]+4
out=folder/'plaque-native.png';board.save(out);(folder/'plaque-native.json').write_text(json.dumps(dict(case=case,local_xyxy=bounds,inputs={k:dict(path=str(p),sha256=sha(p)) for k,p in entries},board=sha(out)),indent=2)+'\n')
