"""Compare two exported tile sizes on identical registered observations."""
from pathlib import Path
import json, time, shutil, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
from fixed_qualitative import checked, sha, REGISTRY, CACHE

d = Path(__file__).resolve().parent
out = Path('docs/results/circular-pupil-576/runtime')
names = ['circular-pupil-576-engine1024-indexed', 'circular-fixed-tile1280']
directories = [CACHE / 'runs' / name for name in names]
while not (directories[1] / 'receipt.json').exists():
    time.sleep(8)
receipts = [json.loads((p/'receipt.json').read_bytes()) for p in directories]
fields = ('registry_sha256', 'references_sha256', 'checkpoint_sha256')
assert all(receipts[0][k] == receipts[1][k] for k in fields)
assert len(receipts[0]['cases']) == len(receipts[1]['cases']) == 37
regions = json.loads(Path('docs/results/unified-multitaper/native-change.json').read_bytes())['rows']
rows = {}
tiles = []
for case,a in receipts[0]['cases'].items():
    b = receipts[1]['cases'][case]
    assert all(a[k] == b[k] for k in ('sensor_xywh','display_ev','noise'))
    imgs = [Image.open(checked(p/case/'restored.png',r['png_sha256'])).convert('RGB') for p,r in zip(directories,[a,b])]
    lin = [np.load(checked(p/case/'linear.npy',r['sensor_chw_sha256'])).astype(np.float64) for p,r in zip(directories,[a,b])]
    diff = np.asarray(imgs[1],np.int16)-np.asarray(imgs[0],np.int16)
    dn = (lin[1]-lin[0])*65535
    rows[case] = dict(rgb_rms=float(np.sqrt(np.mean(diff.astype(float)**2))), rgb_p99=float(np.quantile(abs(diff),.99)), rgb_max=int(np.max(abs(diff))),dn16_rms=float(np.sqrt(np.mean(dn**2))),input_rois=a['sensor_xywh'],noise=a['noise'],ev=a['display_ev'],pngs=[r['png_sha256']for r in (a,b)],linear=[r['sensor_chw_sha256']for r in (a,b)])
    w,h=imgs[0].size
    # Review the actual sky/structure boundary where its registered sub-ROI is available.
    cw, ch = min(w,128), min(h,84)
    left, top = (w-cw)//2, (h-ch)//2
    box = regions.get(case,{}).get('edge_subroi') or [left,top,left+cw,top+ch]
    imgs += [Image.fromarray(np.clip(128+diff*8,0,255).astype(np.uint8))]
    tiles.append((case,[im.crop(box) for im in imgs]))
for i in range(0,len(tiles),8):
    window=tiles[i:i+8];w=max(max(p.width for p in im) for _,im in window)+4
    height=sum(max(p.height for p in im)+34 for _,im in window)
    image=Image.new('RGB',(w*3,height),'#242428');pen=ImageDraw.Draw(image);y=0
    for name,imgs in window:
        pen.text((0,y),name,fill='white')
        for j,(label,im) in enumerate(zip(['1024 tile','1280 tile','Difference x8, 128 = 0'],imgs)):
            pen.text((w*j,y+14),label,fill='white');image.paste(im,(w*j,y+30))
        y+=max(p.height for p in imgs)+34
    image.save(d/f'tile-native-{i//8+1}.png')
shutil.copyfile(directories[1]/'receipt.json',out/'fixed-1280.json')
for k in ['benchmark.json','graph.json']:
    shutil.copyfile(d/'tile1280'/k,out/('1280-'+k))
(out/'fixed-tile-differences.json').write_text(json.dumps(dict(checkpoint=receipts[0]['checkpoint_sha256'],cases=rows,program=sha(Path(__file__)),receipts=[sha(p/'receipt.json')for p in directories],boards=[sha(p)for p in sorted(d.glob('tile-native-*.png'))]),indent=2)+'\n')
for i in [1,5]:shutil.copyfile(d/f'tile-native-{i}.png',out/f'tile-native-{i}.png')
for k in ['larger.py','tile-comparison.py']:shutil.copyfile(d/k,out/k)
arc=Path(json.loads((out.parent/'checkpoint.json').read_bytes())['archive']).parent/'engine1280-GB10';arc.mkdir(exist_ok=True)
for k in ['benchmark.json','graph.json','hidden.plan','hidden.onnx']:
    target=arc/k
    if not target.exists():shutil.copyfile(d/'tile1280'/k,target)
    assert sha(target)==sha(d/'tile1280'/k)
