from pathlib import Path
import sys,time,json,gzip,torch
import numpy as np
from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified
from fixed_qualitative import sha
d=Path(__file__).resolve().parent;out=Path('docs/results/channel-student-512')
reader=d.parent/'texture-transfer/fit.py';ns={'__file__':str(reader),'__name__':'evaluation_sampler'};sys.argv=[str(reader),'evaluation'];src=reader.read_text();exec(src.split('def infer(')[0],ns);exec(src[src.index('def losses('):src.index('rows=[];first=')],ns)
while not (d/'fit.json').exists():time.sleep(4)
fit=json.loads((d/'fit.json').read_bytes());nets={'parent':ns['model']}
ck=json.loads((out/'checkpoint.json').read_bytes());student=json.loads((d/'distill-fit.json').read_bytes())
p=d/(student['binding']['selection']+'.safetensors');nets['initialization']=load_unified(p,student['binding']['initial'])[0].eval();nets['student']=load_unified(ck['archive'],ck['checkpoint_sha256'])[0].eval()
rows=[];start=time.monotonic()
with torch.inference_mode(),ieee_fp32():
 for i in range(72):
    b,k,idx=ns['draw'](1512816+i,True);models={}
    for name,n in nets.items():
     n.set_noise(b['shot'],b['read'])
     y=n(b['raw'],None,b['colors'],b['wb'],b['matrix'],lens_offsets=b['field'],prior_present=b['available'],blur_sigma=b['blur_prior'],sensor_frame=b.get('sensor_frame'),saturation_cutoff=b['saturation_cutoff'])
     loss,m=ns['losses'](y,b,k);models[name]=dict(**m,training_objective=float(loss))
    rows.append(dict(kind=k,sources=idx,examples=len(y),metrics=models))
    if (i+1)%12==0:print(i+1,flush=True)
summary={}
for k in sorted({a['kind'] for a in rows}|{'all'}):
 q=[a for a in rows if k=='all'or a['kind']==k];summary[k]={}
 for name in list(nets)[1:]:
    summary[k][name]={m:float(np.mean([row['metrics'][name][m]-row['metrics']['parent'][m] for row in q if m in row['metrics'][name]])) for m in ('sensor_psnr','display_psnr','training_objective','signed_transfer_bias','transfer_variance','repeat_db') if any(m in row['metrics'][name] for row in q)}
p=out/'heldout-rows.json.gz';p.write_bytes(gzip.compress(json.dumps(rows).encode(),mtime=0));(out/'heldout.json').write_text(json.dumps(dict(summary=summary,seconds=time.monotonic()-start,observations=sha(p),models={'parent':student['binding']['teacher'],'initialization':student['binding']['initial'],'student':ck['checkpoint_sha256']},program=sha(Path(__file__))),indent=2)+'\n')
