"""Pinned inputs. Offline source checks and observation-only decision worker."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image

from sim.g3_raw import require
from sim.g3_split import digest
from sim.g5_rollout import packet, receive

CONFIG = Path("configs/g7.json")
PINS = json.loads(CONFIG.read_bytes())
MODELS = dict(zip("BAC", (Path(p) for p in PINS if p.endswith(".pt")), strict=True))
SHAS = {k:PINS[p.as_posix()] for k,p in MODELS.items()}
RAW = Path("artifacts/G3/run02")
LINKS = RAW/"exports/development/C/val/links.jsonl"
W = Path("artifacts/G5/run")
I = Path("artifacts/G6/i01")


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return list(map(json.loads,p.read_bytes().splitlines()))


def pin(p):
    require(digest(p)==PINS[p.as_posix()], str(p))


def verify():
    for path in PINS:
        pin(Path(path))
    tables = [{x["path"]:x["sha256"] for x in read(Path(f"workflow/evidence/G{i}/manifest.json"))}
              for i in range(3,7)]
    for p,h in PINS.items():
        if p.startswith("artifacts/") or p.startswith("configs/"):
            require(any(t.get(p)==h for t in tables),p)
    for k,p in MODELS.items():
        s=read(p.parent/"selection.json")
        marker=(s if k=="B" else s["selected"])["marker"]
        require(marker==read(p.with_suffix(".json")) and marker["sha256"]==SHAS[k]
                and p.stat().st_size==marker["bytes"],k)
    return PINS


def schedule():
    dev=read(W/"inputs/schedule.json")[12:]
    require([p["seed"] for p in dev]==list(range(510100,510112)) and
            all(p["group"]=="DEV" for p in dev),"DEV")
    return {**{f"DEV{i:02d}":p for i,p in enumerate(dev)},
            **{f"LINK{i}":dict(pair=i,seed=330000+i) for i in range(2)}}


def rgb(raw):
    with Image.open(io.BytesIO(raw)) as im:
        a=np.asarray(im)
        require(im.format=="PNG" and a.dtype==np.uint8 and a.shape==(256,256,3) and a.any(),"RGB")
        return a


def saved(i):
    require(type(i) is int and i in (0,1),"link")
    row=read(I/"start2/schedule.json")[2*i]
    link=rows(LINKS)[166*i]
    p=RAW/link["attempt"]
    require(link["assignment"]==f"val-{i:03d}-g0" and link["episode"]==row["origin"]
            and row["seed"]==330000+i and [row["handoff"]]==rows(p/"handoff.jsonl"),"origin")
    obs=rows(p/"observations.jsonl")
    pairs=[]
    with zipfile.ZipFile(p/"frames.zip") as z:
        for n,c in enumerate(rows(p/"captures.jsonl"),1):
            o,=[a for a in obs if a["step"]==c["step"]]
            fid=f"{row['origin']}_{c['step']:05d}"
            require(c["face"]==n and o["frame_id"]==c["frame_id"]==fid and
                    c["phase"]==f"capture{n}" and all(o[k]==fid+"_"+k+".png" for k in ("work","inspect")),"capture")
            pairs.append((c["step"],o["sim_time"],[rgb(z.read(o[k])) for k in ("work","inspect")]))
    require(len(pairs)==2 and pairs[-1][:2]==(row["handoff"]["step"],row["handoff"]["time"])
            and o["q"]==row["handoff"]["qpos"][:6] and o["gap"]==row["gap"],"handoff")
    return row,pairs


def decision(logit):
    require(type(logit) is float and math.isfinite(logit),"logit")
    return int(logit>=0)


def inspect_pair(caps,tick):
    require(len(caps)==2 and [x[0] for x in caps]==[1,2] and caps[0][1]<caps[1][1]==tick,"incomplete")
    pair=np.stack([x[2][1] for x in caps])
    require(pair.shape==(2,256,256,3) and pair.dtype==np.uint8 and all(x.any() for x in pair)
            and not np.array_equal(*pair),"insufficient inspection")
    return pair


def worker(nonce):
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    from sim.g4_train import read_state, initialize
    from sim.g4_data import tensors
    from sim.g4_model import Decision
    import torch
    out=sys.stdout.buffer
    sys.stdout=sys.stderr
    initialize()
    data,marker=read_state(MODELS["B"])
    require(marker["sha256"]==SHAS["B"] and data["step"]==500 and data["threshold"]==.5,"selection")
    model=Decision(data["stats"])
    model.load_state_dict(data["model"],strict=True)
    require(all(torch.isfinite(x).all() for x in model.state_dict().values()),"B finite")
    model.cuda().eval()
    out.write(packet(dict(nonce=nonce,sha=SHAS["B"])))
    out.flush()
    # Only a pair of ordered RGB arrays. No state, annotations or source paths.
    raw=sys.stdin.buffer.read(2*256*256*3)
    if not raw:
        return
    pair=np.frombuffer(raw,np.uint8).reshape(2,256,256,3)
    pixels,mask=tensors([(pair,[True,True])],"11","cuda")
    result,=model.predict(pixels,mask)
    out.write(packet(dict(nonce=nonce,sha=hashlib.sha256(raw).hexdigest(),result=result)))
    out.flush()


if __name__=="__main__":
    worker(sys.argv[1])

