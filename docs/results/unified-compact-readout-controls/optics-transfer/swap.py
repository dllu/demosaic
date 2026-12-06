"""Measure which trained parameter groups account for the crossed-Bayer change."""
from pathlib import Path
import gzip, json, subprocess, time, sys
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from fixed_qualitative import sha, CACHE

d=Path(__file__).resolve().parent
r=d.parent
root=Path("docs/results")
out=root/"unified-compact-readout-controls"/"optics-transfer"
out.mkdir(exist_ok=True)
names=["circular-pupil-576","cfa-joint-6000"]
checkpoints={n:json.loads((root/n/"checkpoint.json").read_bytes()) for n in names}
weights={n:load_file(c["archive"])for n,c in checkpoints.items()}
def role(k):
    return k.startswith(("lens.","backbone.optical_conditioning.","backbone.optical_decoder.","spectral_coordinates.optical_mix"))
keys=[k for k in sorted(weights[names[0]]) if role(k)]
assert set(weights[names[0]])==set(weights[names[1]]) and len(keys)==17
for n,c in checkpoints.items():assert sha(Path(c["archive"]))==c["checkpoint_sha256"]
labels=[]
for body,optics in [names,names[::-1]]:
    label=body+"-optics-from-"+optics
    w=d/(label+".safetensors")
    with safe_open(checkpoints[body]["archive"],"pt")as archive:meta=archive.metadata()
    if not w.exists() or safe_open(w,"pt").metadata().get("weights")=="EMA optical group ablation":
        state={k:weights[optics if role(k)else body][k] for k in weights[body]}
        metadata={**meta,"weights":"EMA donor initialization","step":"0","study":"optical-group ablation","optical_group_donor":checkpoints[optics]["checkpoint_sha256"],"backbone_donor":checkpoints[body]["checkpoint_sha256"]}
        save_file(state,w,metadata=metadata)
    labels.append(label)
    with (d/(label+".log")).open("a")as log:
        if not (CACHE/"runs"/label/"receipt.json").exists():
            subprocess.run([sys.executable,"scripts/fixed_qualitative.py","render","--mode","unified","--checkpoint",str(w),"--label",label],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([sys.executable,str(r/"shared-plaque/plaque.py"),label,str(w)],stdout=log,stderr=subprocess.STDOUT,check=True)
    rec=CACHE/"runs"/label/"receipt.json"
    assert json.loads(rec.read_bytes())["checkpoint_sha256"]==sha(w)
    (out/(label+"-fixed.json")).write_bytes(rec.read_bytes())
args=[sys.executable,"scripts/score_cab_contrast.py","--output",str(out/"cab.json")]
for n in ["plaque-v1-quality",*names,*labels]:args.extend(["--run",n])
subprocess.run(args,check=True)
import numpy as np
cab=json.loads((out/"cab.json").read_bytes())
summary={}
for k in [*names,*labels]:
    f=r/"shared-plaque/plaque"/(k+"-rows.json")
    j=json.loads(f.read_bytes());ed=next(v["edges"]["60"]for v in j["rows"]if v["excess"]==0)
    summary[k]=dict(checkpoint=j["rows"][0]["weight"],plaque_receipt=sha(f),width=float(np.median([v["width_rgb"]for v in ed])),spread=float(np.median([v["midpoint_spread"]for v in ed])),cab={c:[100*v["coherent_relative_contrast"]for v in h["models"][k]["metrics"]]for c,h in cab["cases"].items()})
    if k in labels:(out/(k+"-plaque.json")).write_bytes(f.read_bytes())
(out/"summary.json").write_text(json.dumps(dict(program=sha(Path(__file__)),trained_parameters=0,swapped_keys=keys,transfer_parameters=sum(weights[names[0]][k].numel()for k in keys),cab_observations=sha(out/"cab.json"),results=summary),indent=2)+"\n")
