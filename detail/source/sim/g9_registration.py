"""Pre-exposure binding. Only the one-shot evaluation command can load the reservation."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from sim.g3_split import validate_rows
from sim.g7_store import canonical,issued,uid,exact,require,sha
from sim.g9_inputs import E,CFG,RAW,ML,NAME,SHAS,placement,put,read,digest,check
from sim.g9_session import design,free

PRE=E/"G9/preopen"
OUT=Path(CFG["output"])
TARGET=OUT/"EVALUATION"
CMD=["-B","-u","-m","tools.check_g9","evaluate","--out",OUT.as_posix(),"--python-ml",str(ML)]
SOURCES=sorted([*Path("sim").glob("*.py"),*Path("configs").glob("*.json"),
                Path("tools/check_g9.py"),Path("workflow/run_job.py")])


def version():
    env="""import json,sys,torch,importlib.metadata as m
print(json.dumps(dict(python=sys.version,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
    device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
    packages={p:m.version(p) for p in ('lerobot','torch','torchvision','numpy','datasets','pyarrow','pillow')})))"""
    ml=json.loads(subprocess.check_output([str(ML),"-B","-c",env]))
    return dict(files={p.as_posix():digest(p) for p in SOURCES},
                sim=sys.version,ml=ml,python=sys.executable,command=CMD,root=str(Path.cwd()),
                executables=[digest(Path(sys.executable)),digest(ML)],models=SHAS,plan=CFG["plan"],
                protocol=CFG["protocol"],inputs=digest(OUT/"inputs.json"))


def git():
    require(subprocess.check_output(["git","status","--porcelain"])==b"","uncommitted changes")
    return subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()


def seal(out,dev):
    require(out==OUT and not TARGET.exists(),"output already used")
    require(dev.parent==OUT and dev.name.startswith("DEV_REHEARSAL_"),"rehearsal")
    inputs=read(out/"inputs.json")
    exact(inputs["inputs"],check(),"sources")
    from sim.g9_report import receipt
    receipt(dev)
    exact(read(dev/"plan.json")["version"],version(),"tested code")
    require(free(out)>32*2**30,"insufficient capacity")
    pre=dict(commit=git(),version=version(),tests=digest(Path("tests/test_g9.py")),rehearsal=dev.as_posix(),
             measurement=digest(dev/"analysis/receipt.json"),arguments=CMD,run=uid())
    put(PRE/"seal.json",pre)
    print(canonical(pre),digest(PRE/"seal.json"))


def release(out,python,arguments):
    require(out==OUT and python==ML,"destination")
    seal=read(PRE/"seal.json")
    require(issued(seal["run"]),"run")
    proof=read(PRE/"handover.json")
    exact(proof,dict(reported_at=proof["reported_at"],message=proof["message"],
          commit=seal["commit"],seal=digest(PRE/"seal.json"),run=seal["run"]),"confirmation evidence")
    require(proof["message"] and datetime.datetime.fromisoformat(proof["reported_at"]).tzinfo,"handover")
    exact(git(),seal["commit"],"version")
    exact(digest(Path("tests/test_g9.py")),seal["tests"],"tests")
    exact(version(),seal["version"],"commit files and environment")
    exact([*arguments[:-1],str(Path(arguments[-1]))],CMD,"evaluation arguments")
    require(free(out)>32*2**30 or TARGET.exists(),"pre-exposure capacity")
    return dict(commit=seal["commit"],seal=proof["seal"],run=seal["run"],evidence=digest(PRE/"handover.json"))


def decode(raw,inputs):
    # Verify before interpreting even the first row.
    require(sha(raw)==CFG["reservation"]==inputs["reservation_metadata_only"],"reservation bytes")
    rows=json.loads(raw)
    validate_rows(read(RAW/"placements.json")+rows,read(RAW/"config.json"))
    require([r["index"] for r in rows]==list(range(100)) and
            [r["seed"] for r in rows]==list(range(340000,340100)) and
            all(r["execution"]=="RESERVED" and r["split"]=="test" and r["block"]=="test-reserved" for r in rows)
            and [sum(r["variant"]==v for r in rows) for v in (0,1,2)]==[50,25,25],"split")
    samples=list(map(placement,rows))
    dev=read(Path("artifacts/G5/run/inputs/schedule.json"))[12:]
    require(not ({r["seed"] for r in dev}&{r["seed"] for r in samples}) and
            not ({(r["x"],r["y"]) for r in dev}&{(r["x"],r["y"]) for r in samples}),"DEV overlap")
    return samples


def exposure(root,proof):
    now=datetime.datetime.now(datetime.timezone.utc)
    mark=dict(**proof,UTC=now.isoformat(),KST=now.astimezone(datetime.timezone(datetime.timedelta(hours=9))).isoformat(),
              pid=os.getpid(),plan=CFG["plan"],arguments=CMD)
    # A committed marker without a durable copy is a block, never a second read.
    put(root/"exposure.json",mark)
    print("EXPOSURE",canonical(mark),flush=True)
    raw=(RAW/NAME).read_bytes()
    with (root/"registered.bin").open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return raw


def plan_for(root,inputs,run_id,ver,dev,raw=None):
    require(issued(run_id),"run")
    if dev:
        require(raw is None and root.name.startswith("DEV_REHEARSAL_"),"development scope")
        samples=inputs["val"][:1]
        marker=None
    else:
        require(root.name=="EVALUATION","run path")
        marker=read(root/"exposure.json")
        require(marker["run"]==run_id and marker["plan"]==CFG["plan"],"exposure")
        samples=decode(raw if raw is not None else (root/"registered.bin").read_bytes(),inputs)
    return dict(run=run_id,mode=root.name,models=SHAS,protocol=CFG["protocol"],python=str(ML),exposure=marker,
                version=ver,inputs=digest(root.parent/"inputs.json"),design=design(samples,inputs["train"],dev))


def issue(out,python,dev,resume=None):
    require(python==ML and python.is_file() and out==OUT,"interpreter or path")
    inputs=read(out/"inputs.json")
    exact(inputs["inputs"],check(),"preflight changed")
    ver=version()
    raw=None
    if dev:
        require(not TARGET.exists(),"already exposed")
        root=resume or out/("DEV_REHEARSAL_"+uid())
        require(root.parent==OUT and root.name.startswith("DEV_REHEARSAL_"),"rehearsal path")
        run_id=read(root/"plan.json")["run"] if resume else uid()
    else:
        root=TARGET
        require(not resume or resume==TARGET,"resume destination")
        args=["-B","-u","-m","tools.check_g9",*sys.argv[1:]]
        if resume:
            exact(args[-2:],["--resume",TARGET.as_posix()],"resume syntax")
            args=args[:-2]
        proof=release(out,python,args)
        run_id=proof["run"]
    if not resume:
        root.mkdir()
        if not dev:
            raw=exposure(root,proof)
    elif not dev:
        mark=read(root/"exposure.json")
        exact({k:mark[k] for k in proof},proof,"original exposure")
    plan=plan_for(root,inputs,run_id,ver,dev,raw)
    path=root/"plan.json"
    if resume and path.exists():
        exact(read(path),plan,"registered plan")
    else:
        require(not (root/"stream").exists() and not (root/"armed.json").exists(),"missing registration")
        put(path,plan)
    print("registered",root,run_id,digest(path),flush=True)
    return root,plan
