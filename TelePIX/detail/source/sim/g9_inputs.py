"""Frozen dependencies. No reservation access here, including for hashing."""
import os
import sys
import shutil
from pathlib import Path
from importlib.metadata import version
from sim.g3_split import digest,validate_placement
from sim.g7_inputs import SHAS,RAW,W,read,rows,verify
from sim.g7_store import canonical,exact,require,uid

CFG=read(Path('configs/g9.json'))
V=Path("artifacts/G8/i03")
E=Path("workflow/evidence")
PROTOCOL=V/"verified/protocol.json"
NAME="test-reservation.json"
ML=Path.home()/"telepix-g3-ml/Scripts/python.exe"


def put(path,value):
    """Same-volume Windows rename refuses replacement, orphan tmp is never input."""
    tmp=path.with_name(path.name+"."+uid()+".tmp")
    with tmp.open("xb") as f:
        f.write(canonical(value).encode())
        f.flush()
        os.fsync(f.fileno())
    require(not path.exists(),"already issued "+str(path))
    tmp.rename(path)


def placement(r):
    x,y,yaw=validate_placement(r)
    return dict(index=r["index"],seed=r["seed"],variant=r["variant"],x=x,y=y,yaw=yaw)


def manifest(i):
    return {r['path']:r['sha256'] for r in read(E/f"G{i}/manifest.json")}


def check():
    inputs=dict(verify())
    def pin(p,h):
        require(p.name!=NAME and digest(p)==h,str(p))
        inputs[p.as_posix()]=h
    pin(PROTOCOL,CFG["protocol"])
    pin(E/"G9/plan.md",CFG["plan"])
    pin(E/"G8/manifest.json",CFG["manifest"])
    data=read(PROTOCOL)
    exact(data["environment"],[sys.version,*map(version,("mujoco","numpy","Pillow"))],"sim")
    exact(data["model"],SHAS,"models")
    for path,h in data["sources"].items():
        pin(Path(path),h)
    for n,h in data["validation"].items():
        pin(V/n,h)
    for k in ("plan","revision"):
        pin(E/"G8/plans"/(data[k]+".md"),data[k])
    require((E/"G8/plans"/(data["plan"]+".md")).read_text(encoding="utf-8-sig").split("## 3.")[1].split("## 4.")[0]==data["spec"],"protocol")
    m=manifest(3)
    pin(RAW/"plan-hashes.json",m[(RAW/"plan-hashes.json").as_posix()])
    h=read(RAW/"plan-hashes.json")
    require(h[NAME]==m[(RAW/NAME).as_posix()]==data["reservation"]==CFG["reservation"],"reserved SHA metadata")
    for n in ("placements.json","config.json"):
        pin(RAW/n,h[n])
        require(h[n]==m[(RAW/n).as_posix()],n)
    pin(V/"stream/events.db",read(V/"attempts.json")["db"])
    return inputs


def train():
    from sim.g5_eval import measure
    schedule=read(W/"inputs/schedule.json")[:12]
    saved=W/"rollout"
    hashes=manifest(5)
    ledger=saved/"ledger.jsonl"
    require(digest(ledger)==hashes[ledger.as_posix()],"Train12 ledger")
    events=rows(ledger)
    result=[]
    for i,x in enumerate(schedule):
        start,end=events[2*i:2*i+2]
        exact(start["assignment"],x,"assignment")
        require(x["seed"]==320000+i and x["group"]=="Train" and
                start["status"]=="RUNNING" and start["attempt"]==end["attempt"]==f"attempt_{i:02d}"
                and end["checkpoint"]==SHAS["A"] and end["seed"]==x["seed"],"identity")
        folder=saved/start["attempt"]
        paths=[k for k in hashes if k.startswith(folder.as_posix()+"/")]
        require(paths and all(digest(Path(k))==hashes[k] for k in paths),"Train evidence")
        exact(read(folder/"end.json"),end,"end")
        result.append(dict(input=x,end=end,verified_files=len(paths),score=measure(folder,end,x)))
    require(len(result)==12,"Train12")
    return result


def preflight(out):
    inputs=check()
    plans=read(V/"registration.json")["schedule"]
    val=[placement(x) for x in read(RAW/"placements.json") if x["split"]=="val"]
    exact(val,[plans[f"VAL{i:02d}"] for i in range(50)],"Val")
    scores=train()
    out.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(out).free
    put(out/"inputs.json",dict(inputs=inputs,train=scores,val=val,models=SHAS,reservation_metadata_only=CFG["reservation"],free=free))
    print("verified",len(inputs),free,"Train12 A1",sum(r["score"]["A1"] for r in scores),digest(out/"inputs.json"))
