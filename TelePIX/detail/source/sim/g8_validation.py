"""Val-only adapter over G7's append-only execution and replay."""
import os
import time
import shutil
import sys
from pathlib import Path
from importlib.metadata import version as package
from sim.g3_split import validate_executable,digest
from sim.g7_inputs import verify,read,RAW,SHAS
from sim.g7_session import History,header,version
from sim.g7_run import Attempt
from sim.g7_store import Journal,owner,uid,issued,canonical,exact,require

PINS=Path("configs/g8.json")


def placements():
    table={r["path"]:r["sha256"] for r in read(Path("workflow/evidence/G3/manifest.json"))}
    for name in ("plan-hashes.json","placements.json","test-reservation.json"):
        p=RAW/name
        require(digest(p)==table[p.as_posix()],name)
        if name!="plan-hashes.json":
            require(digest(p)==read(RAW/"plan-hashes.json")[name],name)
    val=[r for r in read(RAW/"placements.json") if r["split"]=="val"]
    require([r["seed"] for r in val]==list(range(330000,330050)) and
            [sum(r["variant"]==i for r in val) for i in range(3)]==[25,12,13],"Val50")
    return val


def registration(run):
    require(issued(run),"run")
    for p,h in read(PINS).items():
        require(digest(Path(p))==h,p)
    verify()
    schedule={}
    for i,row in enumerate(placements()):
        x,y,yaw=validate_executable(row)
        require(row["index"]==i and row["block"]=="val50","index")
        schedule[f"VAL{i:02d}"]=dict(index=i,x=x,y=y,yaw=yaw,seed=row["seed"],variant=row["variant"])
    return dict(run=run,mode="VAL",config=digest(PINS),models=SHAS,cases=list(schedule),schedule=schedule,
                code=version(Path("sim")),adapter=digest(Path(__file__)),
                env=[sys.version]+[package(k) for k in ("mujoco","numpy","Pillow")],
                rules=dict(first_only=True,n=50,chunk=20,replan=4,ticks=25,dt=.002))


def preflight(out):
    plan=registration(uid())
    out.mkdir(parents=True)
    (out/"registration.json").write_text(canonical(plan),encoding="utf8")
    print(canonical(plan))


def checked(out):
    stored=read(out/"registration.json")
    plan=registration(stored["run"])
    exact(stored,plan,"registration")
    return plan


def run(out,python,resume=False):
    root=out/"stream"
    with owner():
        plan=checked(out)
        j=Journal(root,create=not resume)
        clients={}
        try:
            if not resume:
                j.append(None,"plan",plan)
            h=History(root,plan)
            if resume:
                h.validate(j,True)
                require(not h.closed,"closed")

            session=dict(session=uid(),pid=os.getpid(),python=str(python.absolute()))
            j.append(None,"session",session)
            h.session_start(session)
            while h.index<len(plan["cases"]):
                checkpoint=j.seq,j.head,j.wall
                begin=header(plan,h.index,session,h.prior,uid(),uid())
                key=begin["attempt"]
                case=begin["case"]
                j.append(key,"begin",begin)
                t=time.perf_counter()
                print("begin",case,key,session,flush=True)
                outcome=Attempt(j,begin,root,clients).execute()
                if "B" in clients:
                    clients.pop("B").close(outcome["status"]=="SYSTEM_ERROR")
                j.seq,j.head,j.wall=checkpoint
                h.validate(j,True)
                print("published",case,canonical(outcome),time.perf_counter()-t,
                      (root/"events.db").stat().st_size,shutil.disk_usage(root).free,flush=True)
                if outcome["status"]=="SYSTEM_ERROR":
                    raise RuntimeError("Control stopped. Inspect error event before resume")
            j.append(None,"closed",h.totals())
        finally:
            j.close()
            for client in clients.values():
                client.close(True)
