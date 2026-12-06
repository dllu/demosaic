"""Summarize independent group reversals using the same four native green-mesh crops."""
from pathlib import Path
import hashlib,json,shutil
from PIL import Image,ImageDraw
d=Path(__file__).resolve().parent;r=Path('docs/results');out=r/'photographic-phase-1152/layer-attribution';out.mkdir(exist_ok=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
recipe=json.loads((d/'recipes.json').read_bytes());cols=list(recipe['paths']);summary={}
for f in ['recipes.json','evaluate.py','build.py','publish.py']:shutil.copyfile(d/f,out/f)
for name in cols:
    row=json.loads((d/(name+'.json')).read_bytes());co=row['model']
    assert row['recipe']==sha(d/'recipes.json') and row['program']==sha(d/'evaluate.py') and co['sha256']==recipe['paths'][name]['sha256']
    dst=out/(name+'-cameras.json.gz');shutil.copyfile(d/dst.name,dst)
    shutil.copyfile(d/(name+'.json'),out/(name+'.json'))
    summary[name]=dict(checkpoint=co['sha256'],camera=co['cameras'],observation_sha256=sha(dst),cab={k:[v['coherent_relative_contrast'] for v in rec['metrics']] for k,rec in co['cab'].items()})
root=Path('.cache/fixed-qualitative/runs')
for p in ('iso6400','station-fit'):
    tiles=[]
    for side in ('left','right'):
        reg='fine-green-mesh-'+side
        base=root/'partition-control-384/cab'/p/reg/'restored.png'
        fit=root/'photographic-phase-1152/cab'/p/reg/'restored.png'
        files=[base,d/('entry-only-'+p+'-'+reg+'.png'),d/('upper-decoder-only-'+p+'-'+reg+'.png'),d/('tail-only-'+p+'-'+reg+'.png'),fit]
        tiles.append([Image.open(path).convert('RGB') for path in files])
    w,h=tiles[0][0].size
    board=Image.new('RGB',(5*w+4*4,2*h+36),'#202023');draw=ImageDraw.Draw(board)
    for j,txt in enumerate(('Initial model','Input layers only','Decoder layers only','Output layer only','All trained layers')):
        draw.text((j*(w+4)+2,5),txt,fill='white')
        for i in (0,1):
            assert tiles[i][j].size==(w,h)
            board.paste(tiles[i][j],(j*(w+4),26+i*(h+5)))
    board.save(out/(p+'.png'))
(out/'summary.json').write_text(json.dumps(dict(source=sha(d/'recipes.json'),results=summary,boards={p:sha(out/(p+'.png')) for p in ('iso6400','station-fit')}),indent=2)+'\n')
