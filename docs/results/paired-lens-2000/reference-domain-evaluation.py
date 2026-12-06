"""Score identical linear reconstructions in sensor radiance and reference-white coordinates."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,torch
from confirm_spectral_snr import camera_pair, color_indices, mosaic, PROFILES, SEED, REPEATS, powers, sha, ieee_fp32, load_mode, checkpoint_path, MODES, load_candidate
base=Path('/content/v10/.cache/unified-v10');inp=base/'snr-input'
plan=inp/'plan.json';bank=inp/'bank.npz';wp=base/'paired-lens/ema-002000.safetensors'
out=Path('/content/reference-domain-snr.json')
assert sha(plan)=='8c45a23cbe14c5b8bcede9860b000db01505f6931acef4d037dcb2878cba270c'
inventory=json.loads(plan.read_text());assert sha(bank)==inventory['crop_archive_sha256']
reference=json.loads((inp/'reference.json').read_text())
ref={(i['id'],i['noise']):i for i in reference['rows']};assert len(ref)==1536
with np.load(bank) as bundle: crops=bundle['crops']
q=load_mode('quality',checkpoint_path('quality'),MODES['quality'].sha256)[0];net=load_candidate(wp)[0]
rows=[]
with torch.inference_mode(),ieee_fp32():
 for i,(src,crop) in enumerate(zip(inventory['rows'],crops,strict=True)):
  assert hashlib.sha256(crop.tobytes()).hexdigest()==src['crop_sha256']
  rgb=torch.tensor(crop.astype(np.float32),device='cuda').permute(2,0,1)[None]/65535
  inverse=rgb.new_tensor(src['camera_inverse'])[None];wb=rgb.new_tensor(src['wb'])[None];matrix=inverse.inverse()
  clean,target=camera_pair(rgb*src['exposure'],inverse,wb,reconstruct_highlights=True)
  colors=color_indices(src['pattern'],device='cuda')[None]
  sites=mosaic(clean,colors).clamp_min(0).expand(REPEATS,-1,-1,-1)
  for k,(noise,(a,b)) in enumerate(PROFILES.items()):
   g=torch.Generator(device='cuda').manual_seed(SEED+3*i+k)
   packed=torch.poisson(sites/a,generator=g)*a+torch.randn(sites.shape,device='cuda',generator=g)*b**.5
   packed=((packed.clamp(-.02,1)+.02)/1.02*65535).round()/65535*1.02-.02
   obs=hashlib.sha256(packed.cpu().numpy().tobytes()).hexdigest();old=ref[src['id'],noise];assert old['observation_sha256']==obs
   row=dict(id=src['id'],noise=noise,observation=obs,reference_clipped=float(((rgb*src['exposure'])>1).any(1)[...,12:-12,12:-12].float().mean()))
   for name,model in [('Quality',q),('paired2000',net)]:
    model.set_noise(a,b)
    pred=model(packed,packed.clamp_min(0)*a+b,colors.expand(REPEATS,-1),wb.expand(REPEATS,-1),matrix.expand(REPEATS,-1,-1))
    srgb=matrix @ (pred*wb[:,:,None,None]).flatten(2)
    bounded=((inverse @ srgb.clamp(0,1)).reshape_as(pred)/wb[:,:,None,None])
    def evaluate(x,y):return powers(x[...,12:-12,12:-12],y[...,12:-12,12:-12])
    row[name]=dict(original=evaluate(pred,target),radiance=evaluate(pred,clean),reference_white=evaluate(bounded,target))
    if name=='Quality':assert np.isclose(row[name]['original']['total_snr_db'],old['scores']['Quality']['total_snr_db'],atol=.0004)
   rows.append(row)
  if i%32==0:print('sources',i+1,flush=True)
summary={}
for domain in ('original','radiance','reference_white'):
 for noise in PROFILES:
  sub=[t for t in rows if t['noise']==noise];x=np.array([[r[q][domain]['total_snr_db'] for q in ('Quality','paired2000')] for r in sub]);summary[domain+'/'+noise]=dict(means=x.mean(0).tolist(),delta=float(np.diff(x,axis=1).mean()),wins=int((x[:,1]>x[:,0]).sum()))
payload=dict(plan=sha(plan),archive=sha(bank),quality=MODES['quality'].sha256,candidate=sha(wp),reference=sha(inp/'reference.json'),source=sha(Path(__file__)),device=torch.cuda.get_device_name(),torch=torch.__version__,policies=['original estimator vs reference-white target','original estimator vs integrated sensor radiance','same bounded linear-sRGB projection for each estimator vs reference-white target'],summary=summary,rows=rows)
tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2)+'\n');tmp.replace(out);print(summary,flush=True)
