"""Post-hoc Scan metrics from physical records. No outputs return to the actor."""
from collections import Counter, deque
import json
import math
import hashlib
from PIL import Image

import mujoco as mj
import numpy as np

from sim.g3_raw import require
from sim.g3_split import digest
from sim.g5_rollout import native, ROOT, Transition, encode
from sim.expert_evaluation import optical_quality
from sim.env import Environment


def object_row(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj)==len(pairs), "Duplicate key")
        return obj
    obj = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(obj,dict) and obj, "Expected nonempty object")
    json.dumps(obj, allow_nan=False)
    return obj


def read_json(path):
    return object_row(path.read_text(encoding="utf8"))


def same(x,y):
    return json.dumps(x,sort_keys=True,allow_nan=False)==json.dumps(y,sort_keys=True,allow_nan=False)


def number(x):
    return type(x) is float and math.isfinite(x)


def rows(path):
    if path.exists():
        with path.open(encoding="utf8") as stream:
            for n,line in enumerate(stream,1):
                try:
                    yield object_row(line)
                except Exception as exc:
                    raise ValueError(f"{path}:{n}: {exc}") from exc


def wilson(n,d):
    if not d:
        return None
    z=1.959963984540054
    c=(n+.5*z*z)/(d+z*z)
    r=z*math.sqrt(n*(d-n)/d+.25*z*z)/(d+z*z)
    return [max(0,c-r),min(1,c+r)]


def measure(folder, result, placement):
    env=Environment(ROOT/"configs/g1.json",folder,variant=placement["variant"],seed=placement["seed"],
                    placement=tuple(placement[k] for k in ("x","y","yaw")))
    try:
        return analyze(env,folder,result)
    finally:
        env.close()


def analyze(env,folder,result):
    m,d=env.m,env.d
    pads={m.geom(side+"_pad"+str(i)).id:j for j,side in enumerate(("left","right")) for i in (1,2)}
    table=m.geom("table").id
    part=m.body("part").id
    z0=float(d.qpos[-5])
    reference=None
    captures=list(rows(folder/"captures.jsonl"))
    require(len(captures)==result["captures"] and
            len({r["step"] for r in captures})==len(captures)<=2, "Capture count")
    photos={r["step"]:r for r in captures}
    faces=[None,None]
    speed=deque(maxlen=125)
    ticks=iter(rows(folder/"physics.jsonl"))
    total=lift=lost=maxloss=0
    slip=turn=height=0.
    collision=limit=grasp=dropped=detached=None
    fsm=Transition()
    phases=Counter()
    first_support=None
    replies=iter(rows(folder/"chunks.jsonl"))
    offset=4
    previous=0
    reset=True
    latency=[]
    meta=read_json(folder/"context.json")
    require(result["checkpoint"]==meta["handshake"]["sha"], "Policy SHA mismatch")
    for cycle in rows(folder/"cycles.jsonl"):
        require(cycle["step"]==total and cycle["phase"]==fsm.phase,"Cycle boundary")
        if offset==4:
            reply=next(replies)
            req=reply["request"]
            require(reply["frame_id"]==cycle["frame_id"] and reply["chunk"]==req["seq"]
                    and req["step"]==total and req["reset"]==reset and req["seq"]>previous
                    and req["nonce"]==meta["handshake"]["nonce"], "Bad chunk boundary")
            pics=[]
            for name in ("work","inspect"):
                image=cycle["images"][name]
                path=folder/image["path"]
                require(path.name==cycle["frame_id"]+"_"+name+".png" and digest(path)==image["sha256"],
                        "Policy frame changed")
                with Image.open(path) as f:
                    pics.append(np.asarray(f))
            body=encode(pics,[*cycle["q"],cycle["gap"]])
            require(hashlib.sha256(body).hexdigest()==req["hash"], "Policy input mismatch")
            previous=req["seq"]
            offset=0
            reset=False
            latency.append(reply["seconds"])
        require(cycle["chunk"]==previous and cycle["offset"]==offset and
                cycle["target"]==reply["actions"][0][offset], "Queue mismatch")
        offset+=1
        if cycle["applied"]==0:
            require(cycle["reason"]=="OUT_OF_RANGE","Unexpected zero-step cycle")
            continue
        require(cycle["applied"]==25,"Incomplete cycle")
        phase=cycle["phase"]
        phases[phase]+=1
        q=np.array(cycle["target"])[:6]
        for _ in range(25):
            tick=next(ticks)
            total+=1
            require(tick["tick"]==total and tick["action_id"]==cycle["action_id"]
                    and abs(tick["time"]-total*.002)<1e-8,"Broken physics record")
            ctrl=np.array(tick["ctrl_before"][:6])
            require(np.array_equal(ctrl+np.clip(q-ctrl,-.002,.002),tick["ctrl"][:6])
                    and 255*cycle["target"][6]==tick["ctrl"][6] and tick["bias"]==tick["applied"],
                    "Unexpected actuator command")
            pos=np.array(tick["qpos"])
            vel=np.array(tick["qvel"])
            if np.any((pos[:6]<m.jnt_range[:6,0]) | (pos[:6]>m.jnt_range[:6,1])):
                limit=limit or total
            support=np.zeros(2)
            on_table=False
            for a,b,force in tick["contacts"]:
                if m.geom_bodyid[b]!=part:
                    a,b=b,a
                if m.geom_bodyid[b]==part and a==table:
                    on_table=True
                    if phase in ("settle","approach","grasp"):
                        continue
                if m.geom_bodyid[b]==part and a in pads and phase not in ("settle","approach"):
                    support[pads[a]]+=force
                    continue
                collision=collision or total
            bilateral=min(support)>0
            if reference is not None or bilateral:
                A=np.array(tick["flange"]).reshape(3,3)
                relative=A.T@(pos[-7:-4]-tick["pads"])
                axes=A.T@np.array(tick["part"]).reshape(3,3)
                if reference is None:
                    reference=relative,axes
                    first_support=total
                distance=np.linalg.norm(relative-reference[0])
                angle=np.rad2deg(np.arccos(np.clip((np.trace(axes@reference[1].T)-1)/2,-1,1)))
                slip=max(slip,distance)
                turn=max(turn,angle)
                lost=0 if bilateral else lost+1
                maxloss=max(maxloss,lost)
                height=max(height,pos[-5]-z0)
                lift=lift+1 if bilateral and not on_table and pos[-5]-z0>=.05 else 0
                if lift>=250:
                    grasp=grasp or total
                if grasp and (lost>=25 or distance>.005 or angle>10):
                    detached=detached or total
                if grasp and not bilateral and (on_table or pos[-5]<=z0):
                    dropped=dropped or total
            speed.append([np.linalg.norm(vel[-6:-3]),np.linalg.norm(vel[-3:])])
            if total in photos:
                c=photos[total]
                face=c["face"]
                require(phase==f"capture{face}" and len(speed)==125 and
                        cycle["capture_id"]==c["capture_id"],"Stale capture")
                d.qpos[:]=pos
                d.qvel[:]=vel
                d.ctrl[:]=tick["ctrl"]
                d.time=tick["time"]
                mj.mj_forward(m,d)
                faces[face-1]=optical_quality(env,face,np.asarray(env.cfg["inspect_target"]),list(speed))
                require(digest(folder/c["images"]["inspect"]["path"])==c["images"]["inspect"]["sha256"],
                        "Capture altered")
        event=fsm.advance(float(max(abs(vel[:6]))),float(max(abs(pos[:6]-q))),tick["gap"])
        require(event==cycle["event"],"Transition mismatch")
        if phase!=fsm.phase:
            require(cycle["discarded"]==4-offset,"Queue leakage")
            offset=4
            reset=True
        else:
            require(cycle["discarded"]==0,"Unplanned queue reset")
    require(next(replies,None) is None and latency and max(latency)<=10, "Extra/late reply")
    require(total==result["step"] and next(ticks,None) is None,"Physical count")
    valid=sum(1 for f in faces if f and f["valid"])
    a1=bool(grasp and not (collision or limit or detached or dropped) and result["status"]=="SCAN_ENDED"
            and all(f and f["position"]<=.01 and f["angle"]<=5 for f in faces))
    reasons=[]
    if not a1:
        reasons.append("F01" if fsm.phase in ("approach","settle") or not phases["grasp"] else
                       "F02" if not grasp else "F03")
    if any(f and f["rate"]<.8 for f in faces):
        reasons.append("F04")
    if valid!=2:
        reasons.append("F05")
    if result["status"]=="TIMEOUT":
        reasons.append("F10")
    return dict(ticks=total,phases=phases,forward=len(latency),rtt_s=np.percentile(latency,[0,50,95,100]),
                realtime=result["sim_time"]/result["seconds"],grasp=grasp,detached=detached,dropped=dropped,
                collision=collision,limit=limit,first_support=first_support,relative=reference,
                max_loss=maxloss,max_slip=slip if reference else None,max_rotation=turn if reference else None,
                max_height=height,faces=faces,coverage=valid/2,valid=valid,
                A1=a1,success=a1 and valid==2,reasons=reasons,
                unmeasured=[None if f else result["reason"] or "not captured" for f in faces])


CHECKPOINT = "8a5856bc1bec74523133674f05c5ba8811cbd52e0b5c2f193b8339078b9ec3c1"


def issued(value):
    from uuid import UUID
    return isinstance(value,str) and len(value)==32 and UUID(value).hex==value and UUID(value).version==4


def exception_matches(reason, trace):
    # Decode literal arguments only. Never instantiate a class named by the log.
    import ast
    import re
    if not isinstance(reason,str) or not isinstance(trace,str):
        return False
    header = "Traceback (most recent call last):\n"
    if not trace.startswith(header):
        return False
    call=ast.parse(reason,mode="eval").body
    if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name) or call.keywords:
        return False
    args=tuple(ast.literal_eval(arg) for arg in call.args)
    name=call.func.id
    if reason!=name+"("+", ".join(map(repr,args))+")":
        return False
    message=str(Exception(*args))
    if name=="KeyError" and len(args)==1:
        message=repr(args[0])
    last=trace.rsplit(header,1)[1]
    # An exception can have a multiline message. Match from the first
    # unindented line after the final frame, not a suffix of that message.
    final=re.search(r"(?m)^[^ \t\n]",last)
    if final is None or not last.startswith('  File '):
        return False
    return last[final.start():]==name+(": "+message if message else "")+"\n"


def validate_failure(row, runtime, wall):
    data = row.copy()
    signature = data.pop("record_sha")
    require(signature == hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
            and row["run"] == runtime and number(row["wall"]) and row["wall"] >= wall and row["reason"].strip()
            and exception_matches(row["reason"],row["traceback"]), "Failure provenance")


def validate_attempt(f, item, runtime, wall, sequences, seen, version):
    from sim.g5_rollout import PHASES

    from sim.g5_rollout import measured
    for path in f.iterdir():
        require(path.is_file() and path.resolve()==path.absolute(), "Unexpected path")
    p = item["assignment"]
    end = read_json(f/"end.json") if (f/"end.json").exists() else None
    failure_keys = {"position","status","reason","record_sha","traceback","wall","run","action"}
    if not (f/"context.json").exists():
        require(all(x.name=="end.json" for x in f.iterdir()), "Execution before initialization")
        if end is not None:
            require(set(end)==failure_keys|{"episode","attempt","seed"}, "Initialization fields")
            validate_failure(end,runtime,wall)
            require(end["status"]=="SYSTEM_ERROR" and end["attempt"]==f.name and same(end["seed"],p["seed"])
                    and end["position"]=="initialization" and end["action"] is None
                    and (end["episode"] is None or issued(end["episode"]) and end["episode"] not in seen),
                    "Initialization error")
            if end["episode"] is not None:
                seen.add(end["episode"])
        return end

    c = read_json(f/"context.json")
    ep = c["episode"]
    h = c["handshake"]
    nonce = h["nonce"]
    common = dict(run=runtime,episode=ep,attempt=f.name,seed=p["seed"],policy_mode="ACT",
                  source="REPLAY",checkpoint=CHECKPOINT,decision_id=None,B="NOT_IMPLEMENTED",Sort="NOT_IMPLEMENTED")

    def identity(row):
        require(same({k:row[k] for k in common},common), "Foreign attempt row")

    identity(c)
    require(set(c)==set(common)|{"assignment","handshake","initial","joint_limits"}|
            ({"token"} if version==2 else set()) and set(h)=={"sha","nonce","protocol","config"}
            and same(c["assignment"],p), "Context fields")
    require(issued(ep) and ep not in seen and issued(nonce) and ep!=nonce
            and c["initial"][-7:-5]==[p["x"],p["y"]] and h["sha"]==CHECKPOINT and h["protocol"]=="scan-v1"
            and h["config"]=="8b3ad3ca8e2ad2bc445167473dfb2c35cb7b48b55ac7f7a40230b71869cf59f7",
            "Context identity")
    seen.add(ep)
    token = c["token"] if version==2 else None
    if version==2:
        require(issued(token) and token not in seen, "Episode token")
        seen.add(token)
    # Static initialization, including the real pad separation. No simulation ticks.
    env = Environment(ROOT/"configs/g1.json",f,variant=p["variant"],seed=p["seed"],
                      placement=tuple(p[k] for k in ("x","y","yaw")))
    try:
        m,d=env.m,env.d
        require(same(c["initial"],d.qpos.tolist()) and same(c["joint_limits"],m.jnt_range[:6].tolist()),
                "Initial state or limits")
        state=dict(qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),ctrl=d.ctrl.tolist(),gap=float(measured(env)[6]))
        initial={k:getattr(d,k).copy() for k in ("qpos","qvel","act","ctrl","qacc_warmstart","qfrc_applied")}
    finally:
        env.close()
    diagnostic=runtime=="DIAGNOSTIC_ONLY_ACT_ab01" and f.name.endswith("C")
    names = ("cycles","requests","physics","chunks","captures","error")
    require(all(x.name in {"context.json","end.json","end.npz",*(k+".jsonl" for k in names)}
                or x.name.startswith(ep+"_") and x.suffix==".png" for x in f.iterdir()), "Foreign file")
    cycles,requests,ticks,chunks,captures,errors = [deque(rows(f/(name+".jsonl"))) for name in names]
    json.dumps([c,end,*map(list,(cycles,requests,ticks,chunks,captures,errors))],allow_nan=False)
    empty={name for name in names if (f/(name+".jsonl")).is_file() and not (f/(name+".jsonl")).stat().st_size}
    require(len(errors)<=1, "Duplicate errors")
    error = errors.pop() if errors else None
    latest = pos = None
    if error is not None:
        identity(error)
        validate_failure(error,runtime,wall)
        latest,pos=error["latest"],error["position"]
        require(set(error)==set(common)|{"position","step","sim_time","phase","latest","error","discarded",
                                         "status","reason","traceback","wall","record_sha"}
                and error["error"]==error["reason"] and error["status"] in ("ERROR","DISCONNECTED"), "Error")
        # The deepest source line in episode records which writer operation actually failed.
        import re
        trace=re.search(r'in episode\n +([^\n]+)',error["traceback"])
        if trace:
            src=trace.group(1)
            hints={"step(m,d,":"apply","emit(folder/\"requests":"request","event=fsm.advance":"transition",
                   "frames=env.images":"observe","reply=client.query":"query","capframes=":"capture",
                   "emit(folder/\"captures":"capture","latest[\"images":"images"}
            for start,stage in hints.items():
                if src.startswith(start):
                    require(pos==stage,"Exception traceback position")
    fsm=Transition()
    total=photos=0
    query_times=[]
    clock=0.
    offset=4
    reset=True
    last=terminal=point=None
    empty_allowed=set()
    remaining={x.name for x in f.glob("*.png")}

    def frames(fid):
        info,pics={},[]
        for view in ("work","inspect"):
            name=fid+"_"+view+".png"
            if name not in remaining:
                break
            remaining.remove(name)
            with Image.open(f/name) as im:
                require(im.format=="PNG" and im.mode=="RGB" and im.size==(256,256),"Frame format")
                pic=np.asarray(im)
                require(pic.dtype==np.uint8 and pic.any(),"Empty frame")
                pics.append(pic)
            info[view]=dict(path=name,sha256=digest(f/name))
        return info,pics

    # Construct the sole possible latest record in writer order. A missing
    # write ends the prefix. No subsequent stream may have unconsumed data.
    while not terminal:
        point="observe"
        fid=f"{ep}_{total}"
        if not (cycles or requests or chunks or remaining or (pos and pos!="observe")):
            break
        record=dict(**common,step=total,sim_time=clock,phase=fsm.phase,frame_id=fid,
                    q=state["qpos"][:6],qvel=state["qvel"][:6],ctrl=state["ctrl"],gap=state["gap"],
                    capture_id=None,action_id=None,chunk=None)
        point="images"
        info,pics=frames(fid)
        if len(info)<2 or (pos=="images" and not cycles):
            last=record
            break
        record["images"]=info
        point="query"
        if offset==4:
            if not chunks:
                empty_allowed.add("chunks")
                last=record
                break
            reply=chunks.popleft()
            req=reply["request"]
            if token is None:
                token=req["episode"]
                require(version==1 and issued(token) and token not in seen,"Repeated token")
                seen.add(token)
            seq=sequences.get(nonce,0)+1
            body=encode(pics,record["q"]+[record["gap"]])
            expected=dict(nonce=nonce,episode=token,seq=seq,step=total,reset=reset,
                          hash=hashlib.sha256(body).hexdigest())
            require(same(req,expected),"Chunk request/input hash")
            require(set(reply)=={"request","actions","prediction","seconds","frame_id","chunk"}|
                    ({"sources","adoption","raw_physical"} if diagnostic else set())
                    and reply["frame_id"]==fid and same(reply["chunk"],seq)
                    and number(reply["seconds"]) and 0<=reply["seconds"]<=10,"Chunk attribution")
            for k in ("actions","prediction"):
                arr=np.asarray(reply[k],dtype=object)
                require(arr.shape==(1,20,7) and all(number(v) for v in arr.flat),"Chunk shape or values")
            query_times.append(reply["seconds"])
            sequences[nonce]=seq
            offset=0
            reset=False
            if pos=="query" and not cycles:
                offset=4  # emit raised after writing, before queue.extend
                last=record
                break
        if not cycles and not requests and pos=="query":
            last=record
            break
        target=np.asarray(reply["actions"][0][:4])[offset].tolist()
        record.update(action_id=fid,chunk=seq,offset=offset,target=target,
                      saturated=(np.abs(np.array(target[:6])-state["ctrl"][:6])>.002).tolist())
        offset+=1
        if not (0<=target[6]<=1 and all(lo<=v<=hi for v,(lo,hi) in zip(target,c["joint_limits"]))):
            record.update(applied=0,discarded=4-offset,status="PHYSICAL_FAIL",reason="OUT_OF_RANGE")
            last=record
            empty_allowed.add("cycles")
            if cycles:
                require(same(cycles.popleft(),record),"Out of range")
                terminal=("PHYSICAL_FAIL","OUT_OF_RANGE")
            break
        point="request"
        last=record
        if not requests:
            empty_allowed.add("requests")
            break
        require(same(requests.popleft(),record),"Request mismatch")
        if pos=="request" and not cycles:
            break
        point="apply"
        begin=total
        for _ in range(25):
            if not ticks:
                break
            tick=ticks.popleft()
            total+=1
            clock+=.002
            ctrl=state["ctrl"]
            q=np.array(ctrl[:6])
            sizes=dict(qpos=m.nq,qvel=m.nv,ctrl=7,ctrl_before=7,applied=6,bias=6,
                       pads=3,flange=9,part=9,warnings=len(d.warning))
            require(set(tick)==set(sizes)|{"tick","time","action_id","gap","contacts"}
                    and all(isinstance(tick[k],list) and len(tick[k])==v and (k=="warnings" or all(map(number,tick[k])))
                            for k,v in sizes.items()) and number(tick["gap"])
                    and all(type(v)==int and v>=0 for v in tick["warnings"])
                    and isinstance(tick["contacts"],list)
                    and all(type(pair) is list and len(pair)==3 for pair in tick["contacts"])
                    and all(type(a)==type(b)==int and 0<=a<m.ngeom and 0<=b<m.ngeom and number(force)
                            for a,b,force in tick["contacts"]), "Physics schema")
            require(type(tick["tick"])==int and tick["tick"]==total and same(tick["time"],clock)
                    and tick["action_id"]==fid and same(tick["ctrl_before"],ctrl) and same(tick["applied"],tick["bias"])
                    and tick["ctrl"][:6]==(q+np.clip(target[:6]-q,-.002,.002)).tolist()
                    and tick["ctrl"][6]==255*target[6], "Physical boundary")
            state=tick
        record.update(applied=total-begin,after_step=total,after_time=clock,after_ctrl=state["ctrl"],
                      after_q=state["qpos"][:6]+[state["gap"]])
        if total==begin:
            empty_allowed.add("physics")
        if total-begin<25 or (not cycles and pos=="apply"):
            break
        point="transition"
        if not cycles and pos=="transition":
            break
        event=fsm.advance(max(map(abs,state["qvel"][:6])),
                          float(max(abs(np.array(target[:6])-state["qpos"][:6]))),state["gap"])
        changed=event["phase"]!=fsm.phase
        record.update(event=event,discarded=4-offset if changed else 0,status="RUNNING")
        if changed:
            offset=4
            reset=True
        if changed and event["phase"] in ("capture1","capture2") and fsm.phase in ("rotate","SCAN_ENDED"):
            point="capture"
            cap=f"{ep}_{total}_capture"
            info,pics=frames(cap)
            if len(info)<2:
                break
            if not captures:
                empty_allowed.add("captures")
            if not captures and not (pos=="capture" and latest and latest.get("capture_id")==cap):
                break
            photos+=1
            record["capture_id"]=cap
            if captures:
                require(same(captures.popleft(),dict(step=total,time=clock,capture_id=cap,
                            frame_id=cap,face=photos,images=info)),"Capture link")
            if pos=="capture" and not cycles:
                break
        point="cycle"
        if fsm.phase not in PHASES:
            status={"TIMEOUT":"TIMEOUT","LOST":"PHYSICAL_FAIL","SCAN_ENDED":"SCAN_ENDED"}[fsm.phase]
            record.update(status=status,reason=None if status=="SCAN_ENDED" else fsm.phase)
        if not cycles:
            empty_allowed.add("cycles")
            break
        require(same(cycles.popleft(),record),"Cycle mismatch")
        if not cycles and pos=="cycle" and same(latest,record):
            break
        if record["status"]!="RUNNING":
            terminal=(record["status"],record["reason"])
    require(not remaining and not any((ticks,chunks,requests,cycles,captures)), "Extra records or frames")
    if empty:
        require(len(empty)==1 and (empty<=empty_allowed or
                (empty=={"error"} and not (f/"end.npz").exists() and not terminal)), "Empty stream position")
    if error is not None:
        require(not terminal and pos==point and same(latest,last) and same(error["step"],total)
                and error["phase"]==fsm.phase and same(error["sim_time"],clock)
                and same(error["discarded"],4-offset), "Exception point or latest state")
        terminal=("SYSTEM_ERROR",error["reason"])
    elapsed=math.fsum(query_times)
    if error is not None:
        require(error["wall"]>=wall+elapsed,"Error before queries")
    if (f/"end.npz").exists():
        require(terminal, "Snapshot without terminal")
        with np.load(f/"end.npz") as snap:
            initial["time"]=np.array(0.)
            require(sorted(snap.files)==sorted(initial),"Snapshot members")
            for name,start in initial.items():
                value=snap[name]
                require(value.dtype==start.dtype and value.shape==start.shape and np.isfinite(value).all(),
                        "Snapshot format "+name)
                if total and name=="qacc_warmstart":
                    continue  # no independent post-step warmstart trace
                if name=="qfrc_applied" and total:
                    start[:6]=state["applied"]
                expected=clock if name=="time" else state.get(name,start)
                require(np.array_equal(value,expected),"Snapshot mismatch "+name)
    if end is not None:
        require(terminal and (f/"end.npz").exists() and number(end["seconds"]) and end["seconds"]>0
                and elapsed<=end["seconds"],
                "Incomplete terminal")
        expected=dict(**common,step=total,sim_time=clock,status=terminal[0],reason=terminal[1],
                      phase=fsm.phase,captures=photos,seconds=end["seconds"])
        if error is not None:
            expected.update(error_sha=error["record_sha"])
        require(same(expected,end),"Terminal mismatch")
    return end


def verify_run(run, plans):
    from pathlib import Path
    require(run.resolve()==run.absolute(),"Run path")
    source=ROOT/"artifacts/G5/run/inputs/schedule.json"
    expected=[dict(assignment=r,status="NOT_RUN",attempt=f"attempt_{n:02d}")
              for n,r in enumerate(json.loads(source.read_bytes()))]
    schedule="dbeb101371122313fb45bee85d0923621f62a8bc1c95dbdf92efce12ade71c4e"
    require(digest(source)==schedule and same(plans,expected),"Initial schedule")
    if not (run/"run.json").exists():
        require({x.name for x in run.iterdir()}=={"initial.json"},"Missing metadata")
        return {}
    meta = read_json(run/"run.json")
    runtime = meta["runtime"]
    require(issued(runtime) and meta["schedule"]==schedule and len(plans)==24,"Invalid run")
    require({x.name for x in run.glob("attempt*")} <= {x["attempt"] for x in expected}, "Attempt mapping")
    ledger = deque(rows(run/"ledger.jsonl"))
    if (run/"ledger.jsonl").is_file() and not ledger:
        require((run/"attempt_00").is_dir(),"Premature empty ledger")
    failed = run/"startup_error.json"
    version = meta.get("version",1)
    wall = meta["start"]
    json.dumps([meta,plans,list(ledger)],allow_nan=False)
    require(set(meta)=={"runtime","start","schedule","checkpoint","python_ml"}|({"version"} if version==2 else set())
            and type(version)==int and version in (1,2) and number(wall) and wall>0 and type(meta["python_ml"]) is str
            and meta["python_ml"].strip() and type(meta["checkpoint"]) is str and Path(meta["checkpoint"]).name=="step-9378.pt",
            "Run metadata")
    clients={x.stem for x in run.glob("*.err")}
    require(runtime not in clients,"Run/client collision")
    for x in run.iterdir():
        require(x.resolve()==x.absolute() and (x.name in {"initial.json","run.json","ledger.jsonl",
                "startup_error.json","first.json"} or x.name.startswith("attempt_") or
                (x.suffix==".err" and issued(x.stem))), "Unexpected run entry")
    require(all(x.is_file() for x in run.iterdir() if not x.name.startswith("attempt_")), "Unexpected directory")
    active=None
    if failed.exists():
        error = read_json(failed)
        require(set(error)=={"run","position","action","status","reason","traceback","wall","record_sha"},
                "Startup fields")
        validate_failure(error,runtime,wall)
        require(error["status"]=="ERROR" and error["position"]=="startup" and error["action"] is None
                and not (run/"ledger.jsonl").exists() and not (run/"first.json").exists(), "Startup failure")
    ended = failed.exists()
    seen, sequences, results = clients|{runtime}, {}, {}
    # The initial client opens stderr before mkdir. A replacement is
    # created after RUNNING only when the preceding client failed.
    minimum=int((run/"attempt_00").exists())
    maximum=1
    first_path=run/"first.json"
    first=read_json(first_path) if first_path.exists() else None
    require(first is None or (run/"attempt_00/end.json").is_file(),"Premature first")
    for item in expected:
        f = run/item["attempt"]
        if not f.exists():
            ended = True
            continue
        require(not ended and f.is_dir() and f.resolve()==f.absolute(), "Unexpected attempt path")
        results[f.name] = dict(status="INTERRUPTED")
        if not ledger:
            require(not any(f.iterdir()), "Missing attempt ledger")
            ended = True
            continue
        start = ledger.popleft()
        want = dict(item,status="RUNNING",wall=start["wall"])
        if version==2:
            want["run"]=runtime
        require(same(start,want) and number(start["wall"]) and start["wall"]>=wall, "Attempt start")
        wall = start["wall"]
        if active is None and f.name!="attempt_00":
            maximum+=1
            if (f/"context.json").exists() or ((f/"end.json").exists() and
                                                read_json(f/"end.json").get("episode") is not None):
                minimum+=1
        if (f/"context.json").exists():
            nonce=read_json(f/"context.json")["handshake"]["nonce"]
            require(nonce in clients and (nonce==active or (active is None and nonce not in sequences)), "Client nonce continuity")
            sequences.setdefault(nonce,0)
            active=nonce
        end = validate_attempt(f,item,runtime,wall,sequences,seen,version)
        if end and end["status"]=="SYSTEM_ERROR":
            active=None
        if end is not None:
            wall=max(wall+end.get("seconds",0),end.get("wall",wall))
            if (f/"error.jsonl").exists():
                wall=max(wall,next(rows(f/"error.jsonl"))["wall"])
            if f.name=="attempt_00":
                require(not ledger or first is not None,"Missing first")
                if first is not None:
                    require(set(first)=={"ticks","time","bytes","free"} and same(first["ticks"],end.get("step"))
                            and type(first["free"])==int and first["free"]>=0 and type(first["bytes"])==int
                            and first["bytes"]==sum(x.stat().st_size for x in f.iterdir())
                            and number(first["time"]) and first["time"]>=wall,"First completion")
                    wall=first["time"]
        if end is None or not ledger:
            ended=True
            continue
        require(same(ledger.popleft(),end), "Ledger termination mismatch")
        results[f.name]=end
    require(minimum<=len(clients)<=maximum,"Client stderr count")
    require(not ledger, "Unmatched ledger rows")
    return results


def metrics(args):
    import traceback
    args.out.mkdir()
    plans=None
    try:
        plans=json.loads((args.run/"initial.json").read_text(encoding="utf8"),
                         object_pairs_hook=lambda pairs: unique_assignment(pairs))
        verified=verify_run(args.run,plans)
        report=aggregate(args,plans,verified)
        raw=json.dumps(report,default=native,allow_nan=False,indent=2)
        tmp=args.out/"metrics.tmp"
        tmp.write_text(raw,encoding="utf8")
        tmp.rename(args.out/"metrics.json")
    except Exception as exc:
        conflict=dict(plans=plans,reason=repr(exc),traceback=traceback.format_exc(),run=str(args.run))
        (args.out/"conflict.json").write_text(json.dumps(conflict),encoding="utf8")
        raise
    print({g:report[g]["counts"] for g in ("Train","DEV")})


def unique_assignment(pairs):
    require(len(dict(pairs))==len(pairs),"Duplicate key")
    return dict(pairs)


def aggregate(args,plans,verified):
    report={}
    for group in ("Train","DEV"):
        scores=[]
        counts=Counter()
        for item in plans:
            p=item["assignment"]
            if p["group"]!=group:
                continue
            folder=args.run/item["attempt"]
            result=verified.get(item["attempt"],dict(status="NOT_RUN"))
            if result["status"] in ("SCAN_ENDED","PHYSICAL_FAIL","TIMEOUT"):
                score=measure(folder,result,p)
                status=result["status"]
                if status=="SCAN_ENDED":
                    status="SUCCESS" if score["success"] else "PHYSICAL_FAIL"
            else:
                status=result["status"]
                score=dict(success=False,valid=0,faces=[None,None],unmeasured=[status,status],reasons=[])
            scores.append(dict(placement=p,status=status,attempt=item["attempt"],**score))
            counts[status]+=1
        require(len(scores)==12,"Missing assigned case")
        n=counts["SUCCESS"]
        report[group]=dict(results=scores,counts=counts,n=n,d=12,rate=n/12,wilson=wilson(n,12),
                           valid_faces=Counter(x["valid"] for x in scores),
                           physical={k:sum(bool(x.get(k)) for x in scores)
                                     for k in ("grasp","dropped","detached","collision","limit","A1")},
                           primary=Counter(x["reasons"][0] for x in scores if x["reasons"]),
                           following=Counter(k for x in scores for k in x["reasons"][1:]))
    report["delta"]=report["DEV"]["rate"]-report["Train"]["rate"]
    return report
