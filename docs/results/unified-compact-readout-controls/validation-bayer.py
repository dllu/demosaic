"""Score four Bayer patterns and independent repeats on unseen validation photographs."""

import gzip
import json
import runpy
from pathlib import Path

import numpy as np
import torch
from cfa_repeat_training import crossed_optical_batch
from demosaic.precision import ieee_fp32
from demosaic.unified_inference import load_unified
from fixed_qualitative import sha
from naf_sensor_training import continuous_sensor_profile

output = Path(__file__).resolve().parent
results = Path("docs/results")
helper = results / "unified-cfa-readouts/cross-pattern.py"
scores = runpy.run_path(str(helper))
config = json.loads(Path("configs/ca-corpus.json").read_bytes())
manifest = Path(config["manifest"])
bank = Path(".cache/unified-gat-v1/bank2/bank.json")
assert sha(manifest) == config["manifest_sha256"] == json.loads(bank.read_bytes())["manifest_sha256"]
records = [json.loads(line) for line in manifest.open()]
training_ids = {r["id"] for r in records if r["split"] == "train"}
training_files = {r["cache_sha256"] for r in records if r["split"] == "train"}
extra = Path(".cache/unified-v10/photographic-materials/native-bank/sources.json")
training_ids.update(r["id"] for r in json.loads(extra.read_bytes()))
assert len(training_files) == config["train_sources"]
validation = {r["id"]: r for r in records if r["split"] == "val" and r["id"] not in training_ids and r["cache_sha256"] not in training_files}
rng = np.random.default_rng(640981)
selected = rng.choice(sorted(validation), size=96, replace=False)
parent = "circular-pupil-576"
names = ["Quality", parent, "channel-student-512", "cfa-joint-6000"]
models = {"Quality": scores["quality"], parent: scores["net"]}
weights = {"Quality": scores["mode_digest"]("quality"), parent: scores["c"]["checkpoint_sha256"]}
for name in names[2:]:
    ck = json.loads((results / name / "checkpoint.json").read_bytes())
    assert sha(Path(ck["archive"])) == ck["checkpoint_sha256"]
    weights[name] = ck["checkpoint_sha256"]
    models[name] = load_unified(ck["archive"], weights[name])[0].eval()

rows = []
with torch.inference_mode(), ieee_fp32():
    for i, ident in enumerate(selected):
        row = validation[str(ident)]
        p = manifest.parent / row["cache"]
        assert sha(p) == row["cache_sha256"]
        source = np.load(p, mmap_mode="r")
        side = min(300, *source.shape[:2])
        y, x = [int(rng.integers(k-side+1)) for k in source.shape[:2]]
        photo = torch.from_numpy(np.array(source[y:y+side,x:x+side],dtype=np.int32)).cuda()[None]
        seed = int(rng.integers(2**46))
        shot, read = continuous_sensor_profile(i%7+1, seed, wide_read=True)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        pupil = (None, "circular", "matched-gaussian")[i%3]
        b = crossed_optical_batch(photo, 128, generator, shot, read, pupil=pupil)
        target = b["target"][:1]
        adu = float(2**int(rng.integers(12,17))-1)
        b["raw"] = (b["raw"].clamp(-.03,1)*adu).round()/adu
        b["saturation_cutoff"] = b["raw"].new_full((8,4,1,1),1-.5/adu)
        prediction = {n:scores["metrics"](scores["predict"](models[n], b, n=="Quality"),target,b) for n in names}
        rows.append(dict(id=ident,cache_sha256=sha(p),xywh=[x,y,side,side],seed=seed,shot=shot,read=read,adu=adu,pupil=pupil or "focused",models=prediction))
        if (i+1)%16==0:print(i+1,flush=True)

dest=output/"validation-bayer-rows.json.gz"
dest.write_bytes(gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0))
summary={}
for domain in ["all", "focused", "circular", "matched-gaussian"]:
    selected_rows = [r for r in rows if domain=="all" or r["pupil"]==domain]
    sample = rng.integers(0,len(selected_rows),(12000,len(selected_rows)))
    summary[domain]={}
    for n in names:
        entry={}
        for coord in ["sensor","display","local chroma"]:
            values=np.asarray([r["models"][n][coord] for r in selected_rows])
            entry[coord]={"mean_mse_components":values.mean(0).tolist()}
            for base in ["Quality",parent]:
                ref=np.asarray([r["models"][base][coord] for r in selected_rows])
                deltas=10*np.log10(ref[:,0]/values[:,0])
                entry[coord][base]=dict(mean_db=float(deltas.mean()),paired95=np.quantile(deltas[sample].mean(1),[.025,.975]).tolist(),wins=int((deltas>0).sum()))
        summary[domain][n]=entry
report=dict(sources=len(rows),conditions_per_source=8,training_overlap=0,manifest=sha(manifest),bank=sha(bank),photographic_bank=sha(extra),models=weights,program=sha(Path(__file__)),metric=sha(helper),acquisition=sha(Path("scripts/cfa_repeat_training.py")),optics=sha(Path("scripts/paired_optical_training.py")),observations=sha(dest),summary=summary,columns=["single-view MSE","shared bias","Bayer-dependent error","repeat variability"])
(output/"validation-bayer.json").write_text(json.dumps(report,indent=2)+"\n")
