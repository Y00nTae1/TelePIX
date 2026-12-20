"""Read only post-run measurements. No evaluator channel is connected to a policy."""
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import io
import zipfile
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw
from sim.env import Environment
from sim.expert import Expert,yaw,Failure
from sim.g5_rollout import MINIMUM,PHASES
from sim.g5_eval import measure
from sim.g7_eval import Projection,progress,placement
from sim.g7_store import Journal,canonical,exact,require,sha,owner
from sim.g7_inputs import read,RAW,rgb,SHAS
from sim.g8_validation import History,checked,digest,placements

TARGET=np.array([.63458,.03885,.220])
NORM=np.linalg.norm


def write(path,value):
    text=canonical(value)
    if path.exists():
        require(path.read_text(encoding="utf8")==text,str(path))
    else:
        tmp=path.with_suffix(".part")
        tmp.write_text(text,encoding="utf8")
        tmp.replace(path)


class ValProjection(Projection):
    def __call__(self,row,blobs):
        super().__call__(row,blobs)
        d=self.by_id[row["attempt"]]
        v,k=row["value"],row["kind"]
        src=d["last"]=dict(row=row["id"],stage=v["stage"],phase=v["phase"],tick=v["step"])
        if k=="action":
            d["action"]=v["meta"]["action_id"]
        if k=="physics":
            ticks=v["data"]["ticks"]
            src["action"]=d["action"]
            d.setdefault("sources",{"A":[],"C":[]})[v["stage"]].extend([src]*len(ticks))
            if v["data"]["fault"]:
                d.setdefault("failures",[]).append((dict(src,tick=ticks[-1]["tick"] if ticks else v["step"]),
                                                 "physics_fault",v["data"]["fault"]))
        if k=="decision":
            d["decision_source"]=src
        if k=="capture":
            d.setdefault("photo_sources",[]).append(src)
        if k=="error":
            d.setdefault("failures",[]).append((src,"SYSTEM_ERROR",v))
        if k=="transition" and v["meta"]["event"].get("next_phase")=="TIMEOUT":
            d.setdefault("failures",[]).append((src,"TIMEOUT",v["meta"]))
        if row["kind"]=="context":
            self.by_id[row["attempt"]]["initial"]=row["value"]["meta"]["state"]["qpos"][-7:]


    def scan(self,key,x,partial=False):
        d=self.by_id[key]
        if partial:
            # Only completed transitions go through the G5 scorer. Preserve
            # any remaining measured ticks in the independent stage counts.
            cycles=[c for c in d["cycles"] if c["applied"]]
            if not cycles:
                return None,None
            n=len(cycles)*25
            d=dict(d,cycles=cycles,ticks=d["ticks"][:n],
                   chunks=[c for c in d["chunks"] if c["request"]["step"]<n])

        folder=self.tmp/key
        for name,records in (("physics","ticks"),("chunks","chunks"),("cycles","cycles"),("captures","caps")):
            with (folder/(name+".jsonl")).open("w",encoding="utf8") as f:
                for r in d[records]:
                    f.write(canonical(r)+"\n")
        (folder/"context.json").write_text(canonical(dict(handshake=d["handshake"])))
        last=d["cycles"][-1]
        status=last["event"]["next_phase"] if last["applied"] else "OUT_OF_RANGE"
        end=dict(checkpoint=SHAS["A"],captures=len(d["caps"]),step=len(d["ticks"]),status=status,
                 reason=status,sim_time=len(d["ticks"])*.002,seconds=d.get("stop",d["start"]+1)-d["start"])
        result=measure(folder,end,x)
        result["last"]=last.get("event")
        if last["applied"]:
            ev=last["event"]
            result["shortfall"]=dict(speed=max(0,ev["velocity"]-.03),error=max(0,ev["error"]-.02),
                                     cycles=max(0,5-ev["stable"]))
        if partial:
            result["partial"]=True
            return result,None
        return result,None


def chronology(d,entry,x,tmp):
    """Score observed ticks, including a fault or a batch awaiting transition."""
    ticks=d.get("ticks",[])
    score=entry["A"] or {}
    complete=score.get("ticks",0)
    seen={}
    events=[]
    s=entry["summary"]
    def add(kind,src,t,detail):
        events.append(dict(kind=kind,row=src["row"],stage=src["stage"],phase=src["phase"],
                           tick=t,action=src.get("action"),evidence=detail))
    if ticks:
        env=scene(x,tmp)
        try:
            m=env.m
            pads={m.geom(side+"_pad"+str(i)).id:j for j,side in enumerate(("left","right")) for i in (1,2)}
            table=m.geom("table").id
            part=m.body("part").id
            z0=float(env.d.qpos[-5])
            reference=None
            lost=lift=0
            for i,p in enumerate(ticks):
                src=d["sources"]["A"][i]
                t=p["tick"]
                phase=src["phase"]
                require(t==i+1 and p["action_id"]==src["action"] and abs(p["time"]-.002*t)<1e-8,"tick binding")
                def mark(k,detail):
                    if k not in seen:
                        seen[k]=t
                        if k not in ("grasp","first_support"):
                            add(k,src,t,detail)
                pos=np.asarray(p["qpos"])
                if np.any((pos[:6]<m.jnt_range[:6,0]) | (pos[:6]>m.jnt_range[:6,1])):
                    mark("limit",pos[:6].tolist())
                support=[0.,0.]
                on_table=False
                for a,b,force in p["contacts"]:
                    if m.geom_bodyid[b]!=part:
                        a,b=b,a
                    if m.geom_bodyid[b]==part and a==table:
                        on_table=True
                        if phase in ("settle","approach","grasp"):
                            continue
                    if m.geom_bodyid[b]==part and a in pads and phase not in ("settle","approach"):
                        support[pads[a]]+=force
                        continue
                    mark("collision",dict(contacts=p["contacts"],pair=[m.geom(a).name,m.geom(b).name]))
                bilateral=min(support)>0
                if bilateral or reference is not None:
                    R=np.reshape(p["flange"],(3,3))
                    rel=R.T@(pos[-7:-4]-p["pads"])
                    axes=R.T@np.reshape(p["part"],(3,3))
                    if reference is None:
                        reference=rel,axes
                        mark("first_support",support)
                    lost=0 if bilateral else lost+1
                    lift=lift+1 if bilateral and not on_table and pos[-5]-z0>=.05 else 0
                    if lift>=250:
                        mark("grasp",lift)
                    if "grasp" in seen:
                        distance=NORM(rel-reference[0])
                        angle=np.rad2deg(np.arccos(np.clip((np.trace(axes@reference[1].T)-1)/2,-1,1)))
                        if lost>=25 or distance>.005 or angle>10:
                            mark("detached",dict(lost=lost,distance=distance,angle=angle))
                        if not bilateral and (on_table or pos[-5]<=z0):
                            mark("dropped",support)
            for k in ("limit","collision","grasp","first_support","detached","dropped"):
                exact(seen.get(k) if seen.get(k,complete+1)<=complete else None,score.get(k),k)
        finally:
            env.close()
    for src,face in zip(d.get("photo_sources",[]),score.get("faces",[])):
        if face and not face["valid"]:
            add("invalid_capture",src,src["tick"],face)
    if entry.get("correct") is False:
        src=d["decision_source"]
        add("incorrect_decision",src,src["tick"],entry["progress"]["decision"])
    for k in ("collision","drop"):
        detail=(entry["C"] or {}).get(k)
        if detail:
            t=detail.get("tick",detail.get("step"))
            i,=[i for i,p in enumerate(d["sort"]) if p["tick"]==t]
            add(k,d["sources"]["C"][i],t,detail)
    for src,kind,detail in d.get("failures",[]):
        add(kind,src,src["tick"],detail)
    last=d.get("last",dict(row=None,phase=None,stage=None,tick=None))
    status=s["status"]
    terminal=dict(status=status,ticks=s["ticks"],pending=s.get("pending"),**last)
    if status=="INTERRUPTED":
        terminal.update(last_recorded=last,tick=None,row=None)
    terminal["reason"]=next((e["evidence"] for e in events if e["kind"]==status),status)
    events.sort(key=lambda e:(e["row"],e["tick"] if e["tick"] is not None else float("inf")))
    if not entry["e2e"] and not any(e["kind"]==status for e in events):
        # A deliberately interrupted suffix has no observed termination tick.
        add(status,dict(last,row=None) if status=="INTERRUPTED" else last,
            None if status=="INTERRUPTED" else last["tick"],s)
    first=[e for e in events if (e["row"],e["tick"])==(events[0]["row"],events[0]["tick"])]
    end=ticks[-1] if ticks else None
    return dict(observed=seen,first=first,events=events,terminal=terminal,
                A_ticks=len(ticks),transition_ticks=complete,pending_ticks=len(ticks)-complete,
                last_A_tick=end["tick"] if end else None,
                last_A_mm=1000*NORM(np.subtract(end["pads"],end["qpos"][-7:-4])) if end else None)


def evaluate(h,projection):
    planned=h.plan["cases"]
    attempts=[]
    for record in h.results:
        case,key,s=record["case"],record["attempt"],record["summary"]
        entry=dict(**record,A=None,C=None,first_difference=None,correct=None,e2e=False,final=False,
                   C_started=False,pixel_delta=None)
        d=projection.by_id.get(key,{})
        log=entry["progress"]=d.get("progress",progress())
        entry["C_started"]=bool(d.get("sort"))
        entry["pixel_delta"]=d.get("delta")
        entry["unrecorded_possible"]=s["status"] in ("INTERRUPTED","SYSTEM_ERROR")
        complete=s["status"] not in ("INTERRUPTED","SYSTEM_ERROR")
        x=h.plan["schedule"][case]
        require("pair" not in x,"VAL only")
        if d.get("cycles"):
            finished=d["cycles"][-1].get("event",{}).get("next_phase") in ("SCAN_ENDED","TIMEOUT")
            entry["A"],entry["first_difference"]=projection.scan(key,x,not (complete or finished))
        if log["decision"] is not None:
            label=int(x["variant"]!=0)
            entry["correct"]=int(log["decision"]["defect"])==label
            if entry["C_started"]:
                goal=log["goal"]["goal"]
                def score(g):
                    result=placement(d["sort"],d["origin"],g,x["variant"])
                    ok=bool(complete and s["status"]=="SORT_ENDED" and result["stable"]>=250 and result["release"]
                            and not result["collision"] and not result["drop"])
                    return dict(**result,success=ok)
                entry["C"]=score(goal)
                entry["label_bin"]=entry["C"] if label==goal else score(label)
                entry["final"]=entry["label_bin"]["success"]
                entry["e2e"]=bool(entry["A"] and entry["A"]["success"] and entry["correct"] and entry["C"]["success"])
        entry["history"]=chronology(d,entry,x,projection.tmp)
        attempts.append(entry)
    return aggregate(h,attempts)


def aggregate(h,attempts):
    planned=h.plan["cases"]
    first={}
    for entry in attempts:
        first.setdefault(entry["case"],entry)
    dev=[c for c in planned if c.startswith("VAL")]
    formal=[first[c] for c in dev if c in first]
    counted=[x for x in formal if x["correct"] is not None]
    def defect(x):
        return h.plan["schedule"][x["case"]]["variant"]!=0
    def rate(n,den=None):
        if den is None:
            den=len(dev)
        return dict(n=n,d=den,rate=n/den if den else None)
    truepositive=sum(defect(x) and x["correct"] for x in counted)
    rates=dict(grasp=rate(sum(bool((x["A"] or {}).get("grasp")) for x in formal)),
               faces=rate(sum((x["A"] or {}).get("valid")==2 for x in formal)),
               observed=rate(sum(len(x["progress"]["captures"])==2 for x in formal)),
               decision=rate(len(counted)),accuracy=rate(sum(x["correct"] for x in counted),len(counted)),
               recall=rate(truepositive,sum(defect(x) for x in counted)),
               detection=rate(truepositive,sum(h.plan["schedule"][c]["variant"]!=0 for c in dev)),
               sort=rate(sum(bool(x["C"] and x["C"]["success"]) for x in formal),sum(x["C_started"] for x in formal)),
               e2e=rate(sum(x["e2e"] for x in formal)),final=rate(sum(x["final"] for x in formal)))
    return dict(run=h.plan["run"],mode=h.plan["mode"],closed=h.closed,totals=h.totals(),rates=rates,
                historical=h.historical,unpublished=getattr(h,"unpublished",None),
                missing=[c for c in planned if c not in first],attempts=attempts)



def valid(position,angle,normal,linear,angular,shortest,rate):
    values=[position,angle,normal,linear,angular,shortest,rate]
    require(np.isfinite(values).all() and min(values)>=0 and rate<=1,"optical quantity")
    return bool(position<=.01 and max(angle,normal)<=5 and linear<.01 and angular<.1
                and shortest>=10 and rate>=.8)


def signed(R,face):
    if NORM(R[:2,0])<1e-12:
        return None
    return (np.degrees(np.arctan2(R[1,0],R[0,0]))-180*(face-1)+180)%360-180


def pixels(poly):
    # Projected convex polygon tested against the unbounded sensor grid.
    lo=np.floor(poly.min(0)).astype(int)
    hi=np.ceil(poly.max(0)).astype(int)
    x,y=np.mgrid[lo[0]:hi[0],lo[1]:hi[1]]
    z=np.stack((x,y),axis=-1).reshape(-1,2)+.5
    edge=np.roll(poly,-1,axis=0)-poly
    cross=(z[:,None,:]-poly)@np.array([[0,-1],[1,0]])
    side=(cross*edge).sum(2)
    points=z[(side>=0).all(1)|(side<=0).all(1)]
    return len(points),points[((points>=0)&(points<256)).all(1)],min(NORM(edge,axis=1))


def restore(env,r):
    d=env.d
    d.qpos[:],d.qvel[:],d.ctrl[:]=r["qpos"],r["qvel"],r["ctrl"]
    d.time=r.get("sim_time",r.get("time"))
    mj.mj_forward(env.m,d)


def optics(env,face,seq,ref):
    require(len(seq)==125 and face in (1,2),"stability")
    vel=np.array([r["qvel"][-6:] for r in seq]).reshape(125,2,3)
    lin,ang=NORM(vel,axis=2).max(0)
    restore(env,seq[-1])
    d,m=env.d,env.m
    obj=d.body("part")
    pos,R=obj.xpos,obj.xmat.reshape(3,3)
    cam=d.camera("inspect")
    eye,U=cam.xpos,cam.xmat.reshape(3,3)
    scale=128/np.tan(np.radians(float(m.cam_fovy[cam.id]))/2)
    s=3-2*face
    world=pos+.037*s*R[:,0]+.006*np.array([[-1,-1],[1,-1],[1,1],[-1,1]])@R[:,1:].T
    local=(world-eye)@U
    require((local[:,2]<0).all(),"projection behind camera")
    poly=128+local[:,:2]*[-scale,scale]/local[:,2,None]
    total,inside,shortest=pixels(poly)
    seen=0
    hits=Counter()
    gid=np.zeros(1,np.int32)
    group=np.array([1,1,1,0,0,0],np.uint8)
    for x,y in inside:
        ray=U@[(x-128)/scale,(128-y)/scale,-1]
        t=mj.mj_ray(m,d,eye,ray,group,True,-1,gid)
        name=m.geom(int(gid[0])).name if gid[0]>=0 else "background"
        hits[name]+=1
        depth=s*R[:,0]@(eye+t*ray-pos)
        if name in ("core",f"boss{face}") and .0349<=depth<=.0381:
            seen+=1
    def degrees(x):
        return np.degrees(np.arccos(np.clip(x,-1,1)))
    angle=degrees((np.trace(R@np.diag([s,s,1]))-1)/2)
    normal=degrees(s*R[:,0]@(eye-pos)/NORM(eye-pos))
    distance=NORM(pos-TARGET)
    ratio=seen/total if total else 0.
    result=dict(face=face,pixels=total,visible=seen,first_hit=dict(hits),angle=angle,
                normal=normal,position=distance,linear=lin,angular=ang,shortest=shortest,rate=ratio,
                valid=valid(distance,angle,normal,lin,ang,shortest,ratio))
    diff={}
    for k,v in result.items():
        if k in ("face","pixels","visible","first_hit","valid"):
            exact(ref[k],v,k)
        else:
            diff[k]=abs(v-ref[k])
            require(diff[k]<1e-7,(k,v,ref[k]))
    return dict(**result,inside=len(inside),outside=total-len(inside),unseen=len(inside)-seen,
                position_mm=1000*distance,yaw=signed(R,face),diff=diff,tick=seq[-1].get("step",seq[-1].get("tick")))


def trajectory(start,samples):
    def calc(rows):
        if not rows:
            return None
        ds=[1000*NORM(np.subtract(p,q)) for t,k,p,q in rows]
        return dict(min_mm=min(ds),min_tick=rows[np.argmin(ds)][0],end_mm=ds[-1],end_tick=rows[-1][0])
    return dict(initial_m=start[:3] if start else None,end_m=samples[-1][3] if samples else None,
                all=calc(samples),approach=calc([r for r in samples if r[1]=="approach"]))


def scene(x,tmp):
    return Environment("configs/g1.json",Path(tmp),variant=x["variant"],seed=x["seed"],
                       placement=(x["x"],x["y"],x["yaw"]))


def expert(row,x,tmp,hashes):
    dirs=list((RAW/"raw"/row["id"]).iterdir())
    folder,=[p for p in dirs if (p/"COMMITTED.json").exists()]
    def data(name):
        path=folder/name
        raw=path.read_bytes()
        h=sha(raw)
        require(h==hashes[path.as_posix()],name)
        if name!="COMMITTED.json":
            require(h==marker["files"][name],name)
        return raw
    def rows(name):
        return list(map(json.loads,data(name+".jsonl").splitlines()))
    marker=json.loads(data("COMMITTED.json"))
    result=json.loads(data("result.json"))
    exact(result["placement_record"],row,"placement")
    require(result["case"]==marker["assignment"]==row["id"] and
            result["attempt"]==marker["attempt_id"]==folder.name and result["status"]=="DONE","commit")
    episode=result["episode"]
    caps=rows("captures")
    observations=rows("observations")
    obs={r["step"]:r for r in observations}
    require(len(obs)==len(observations),"observation order")
    refs=rows("optics")
    images=json.loads(data("frame-hashes.json"))
    faces=[]
    t=caps[-1]["step"]
    wanted={v for c in caps for v in range(c["step"]-124,c["step"]+1)}
    ticks={}
    grasp=support=None
    for i,line in enumerate(data("contact.jsonl").splitlines(),1):
        if i>t:
            break
        if i in wanted or b'"lift_ticks": 250,' in line or (support is None and b'"support": [0.0, 0.0]' not in line):
            r=json.loads(line)
            require(r["step"]==i and abs(r["sim_time"]-.002*i)<1e-8,"clock")
            if min(r["support"])>0:
                support=support or i
            if r["lift_ticks"]>=250:
                grasp=grasp or i
            if i in wanted:
                ticks[i]=r
    env=scene(x,tmp)
    try:
        with zipfile.ZipFile(io.BytesIO(data("frames.zip"))) as z:
            require(len(z.namelist())==len(set(z.namelist())),"duplicate frame")
            for face,c,ref in zip((1,2),caps,refs,strict=True):
                step=c["step"]
                fid=f"{episode}_{step:05d}"
                o=obs[step]
                require(fid==o["frame_id"]==c["frame_id"] and c["face"]==face and
                        ref["step"]==step and ref["capture_id"]==c["capture_id"]==fid+f"_face{face}"
                        and o["sim_time"]==ticks[step]["sim_time"],"frame")
                for camera in ("work","inspect"):
                    name=fid+"_"+camera+".png"
                    raw=z.read(name)
                    require(o[camera]==name and sha(raw)==images[name],"camera")
                    rgb(raw)
                faces.append(dict(**optics(env,face,[ticks[j] for j in range(step-124,step+1)],ref),**{"id":c["capture_id"]}))
    finally:
        env.close()
    samples=[(r["step"],r["phase"],r["pad"],r["part"][:3]) for r in rows("eval") if r["step"]<=t]
    return dict(case=f'VAL{row["index"]:02d}',mode="EXPERT",input=x,folder=folder.as_posix(),episode=episode,
                attempts=sorted(p.name for p in dirs),faces=faces,coverage=sum(f["valid"] for f in faces)/2,
                history=dict(terminal=dict(status=result["status"],ticks=result["ticks"])),
                run_id=result["run_id"],first_support=support,grasp=grasp,metrics=result["metrics"],initial=result["initial_part_pose"],
                trajectory=trajectory(result["initial_part_pose"],samples),first_failure=None)


def residuals(d):
    cycles=[c for c in d["cycles"] if "event" in c]
    chunks={c["chunk"]:c for c in d["chunks"]}
    table=[]
    for i,c in enumerate(cycles):
        e=c["event"]
        if e["phase"]==e["next_phase"] and i+1<len(cycles):
            continue
        n=PHASES.index(e["phase"])
        window=cycles[max(0,i-4):i+1]
        v=max(a["event"]["velocity"] for a in window)
        err=max(a["event"]["error"] for a in window)
        conditions=dict(time=e["count"]>=MINIMUM[n],speed=v<=.03,error=err<=.02,
                        held=n<2 or e["held"],not_lost=e["lost"]<5,history=e["count"]>=5)
        tail=[]
        for a in window:
            t=d["ticks"][a["step"]+24]
            ch=chunks[a["seq"]]
            tail.append(dict(step=a["step"],action=a["action_id"],offset=a["offset"],
                             seq=a["seq"],reset=ch["request"]["reset"],discarded=a["discarded"],
                             raw=ch["prediction"][0][a["offset"]],target=a["target"],ctrl=t["ctrl"],
                             contacts=t["contacts"],state=t["qpos"][:6],event=a["event"]))
        table.append(dict(phase=e["phase"],next=e["next_phase"],tick=c["step"]+25,
                          deficits=dict(speed=max(0,v-.03),error=max(0,err-.02),
                                        stable_ticks=25*max(0,5-e["stable"]),gap=0 if n<2 else max(.035-e["gap"],0,e["gap"]-.045)),
                          conditions=conditions,without={k:all(b for a,b in conditions.items() if a!=k)
                                                         for k in ("speed","error","time","held")},tail=tail))
    return table


def act(entry,d,x,tmp):
    score=entry["A"] or {}
    phase={r["step"]//25:r["phase"] for r in d.get("cycles",[])}
    ticks=d.get("ticks",[])
    samples=[(r["tick"],phase[i//25],r["pads"],r["qpos"][-7:-4]) for i,r in enumerate(ticks)
             if (i+1)%25==0]
    faces=[None,None]
    if d.get("caps"):
        env=scene(x,tmp)
        try:
            for c in d["caps"]:
                f,t=c["face"],c["step"]
                faces[f-1]=dict(**optics(env,f,ticks[t-125:t],score["faces"][f-1]),id=c["capture_id"])
        finally:
            env.close()
    reasons=list(score.get("reasons",[]))
    if entry["correct"] is False:
        reasons.append("F06" if score.get("valid")==2 else "F07")
    if entry["C_started"] and not (entry["C"] or {}).get("success"):
        reasons.append("F09" if (entry["C"] or {}).get("drop") else "F08")
    history=entry["history"]
    first=history["first"]
    failure="+".join(sorted({e["phase"]+"/"+e["kind"] if e["kind"]=="TIMEOUT" else e["kind"] for e in first}))
    status=entry["summary"]["status"]
    missing=[None if f else status for f in faces]
    return dict(case=entry["case"],attempt=entry["attempt"],mode="ACT",input=x,faces=faces,
                coverage=sum(bool(f and f["valid"]) for f in faces)/2,
                initial=d.get("initial"),trajectory=trajectory(d.get("initial"),samples),
                transitions=residuals(d) if d else [],collision=history["observed"].get("collision"),history=history,
                first_failure=failure or None,
                reasons=reasons,unmeasured=missing)


def stats(values):
    measured=[x for x in values if x is not None]
    return dict(n=len(measured),missing=len(values)-len(measured),
                p=np.percentile(measured,[0,10,50,90,100]) if measured else None)


def distributions(rows):
    out={"coverage":stats([r["coverage"] for r in rows]),"failure":Counter(str(r["first_failure"]) for r in rows)}
    out["terminal"]=Counter(str((r.get("history") or {}).get("terminal",{}).get("status")) for r in rows)
    out["timeout_phase"]=Counter(e["phase"] for r in rows for e in r.get("history",{}).get("events",[]) if e["kind"]=="TIMEOUT")
    for phase in ("all","approach"):
        for name in ("min_mm","end_mm"):
            out[phase+"_"+name]=stats([(r["trajectory"][phase] or {}).get(name) for r in rows])
    for i in range(2):
        faces=[r["faces"][i] or {} for r in rows]
        for k in ("position_mm","angle","yaw","normal","pixels","inside","outside","visible","unseen","shortest","rate"):
            values=[f.get(k) for f in faces]
            out[f"{i+1}_{k}"]=stats(values)
            if k=="yaw":
                out[f"{i+1}_abs_yaw"]=stats([abs(v) if v is not None else None for v in values])
        out[f"{i+1}_valid"]=sum(bool(f.get("valid")) for f in faces)
    return out


def _measure(out,stage):
    plan=checked(out)
    root=out/"stream"
    with TemporaryDirectory(dir=out) as tmp:
        j=Journal(root,readonly=True)
        h=History(root,plan)
        projection=ValProjection(Path(tmp))
        try:
            h.validate(j,False,projection)
            require(h.closed and h.index==50,"unfinished")
            head=j.head
            begins=[json.loads(s)["value"] for s, in j.db.execute("SELECT raw FROM events WHERE json_extract(raw,'$.kind')='begin'")]
        finally:
            j.close()
        print("validated",head,h.totals(),flush=True)
        report=evaluate(h,projection)
        report.update(head=head,db=digest(root/"events.db"),begins=begins)
        first={}
        for entry in report["attempts"]:
            case=entry["case"]
            if case not in first:
                first[case]=act(entry,projection.by_id.get(entry["attempt"],{}),plan["schedule"][case],tmp)
        actual=list(first.values())
        print("ACT",report["rates"],flush=True)
        hashes={r["path"]:r["sha256"] for r in read(Path("workflow/evidence/G3/manifest.json"))}
        demo=[]
        for row,a in zip(placements(),actual,strict=True):
            ref=expert(row,a["input"],tmp,hashes)
            if a["initial"] is not None:
                exact(a["initial"],ref["initial"],"paired setup")
            demo.append(ref)
            print(ref["case"],a["first_failure"],ref["grasp"],flush=True)
        groups=dict(ACT=actual,EXPERT=demo)
        summary={k:distributions(v) for k,v in groups.items()}
        summary["max_diff"]={k:max(f["diff"][k] for rows in groups.values() for r in rows for f in r["faces"] if f)
                             for k in demo[0]["faces"][0]["diff"]}
        write(stage/"attempts.json",report)
        write(stage/"episodes.json",groups)
        write(stage/"summary.json",summary)
        write(stage/"measured.json",receipt(out,stage))
        print(canonical(summary))


def receipt(out,stage=None):
    return {name:digest((out if name in ("registration.json","stream/events.db") else stage or out)/name) for name in ("registration.json","stream/events.db","episodes.json","attempts.json","summary.json")}


def source_check(out,plan,report,groups,stage=None):
    # Only control rows are needed after the full History pass. Reconcile
    # publication, first-attempt order and the optical sample universe.
    h=History(out/"stream",plan)
    j=Journal(h.root,readonly=True)
    starts=[]
    captures={}
    try:
        rows=j.db.execute("SELECT id,raw,hash FROM events WHERE json_extract(raw,'$.kind') IN ('plan','begin','capture','commit','interrupted','closed') ORDER BY id")
        for seq,raw,head in rows:
            event=json.loads(raw)
            k,v=event["kind"],event["value"]
            if k=="plan":
                exact(v,plan,"registration")
            if k=="begin":
                starts.append(v)
                captures[v["attempt"]]=[]
            if k=="capture":
                captures[event["attempt"]].append(v["meta"])
            if k in ("commit","interrupted"):
                h.results.append(v)
                h.index+=int(k=="commit")
        require(k=="closed" and seq==j.db.execute("SELECT max(id) FROM events").fetchone()[0] and
                head==report["head"] and h.index==50,"final event")
        h.closed=True
        exact(v,h.totals(),"terminal totals")
        exact(report["begins"],starts,"begins")
    finally:
        j.close()
    first={}
    for record,entry in zip(h.results,report["attempts"],strict=True):
        exact({key:entry[key] for key in record},record,"commit")
        caps=captures[record["attempt"]]
        exact(entry["progress"]["captures"],caps,"capture history")
        first.setdefault(entry["case"],caps)
    for case,a in zip(plan["cases"],groups["ACT"],strict=True):
        exact([(f["id"],f["tick"],f["face"]) for f in a["faces"] if f],
              [(c["capture_id"],c["step"],c["face"]) for c in first[case]],"measured faces")
    expected=aggregate(h,report["attempts"])
    exact({key:report[key] for key in expected},expected,"first-attempt denominators")
    exact(read((stage or out)/"measured.json"),receipt(out,stage),"measurement receipt")


def protocol(out):
    return freeze_protocol(out)


def replay(out,case):
    return view(out,case)

def levels(values):
    signs={}
    for side in (-1,1):
        xs=[abs(x) for x in values if x is not None and x*side>0]
        p=np.percentile(xs,[50,90]) if len(xs)>=5 else None
        signs[str(side)]=dict(n=len(xs),p=p,eligible=bool(p is not None and 0<p[0]<p[1]<=5))
    natural=all(r["eligible"] for r in signs.values())
    pair=lambda s:[s*v for v in (signs[str(s)]["p"] if natural else (2,5))]
    return dict(natural=natural,signs=signs,primary=[0,*pair(-1),*pair(1)],stress=[-10,10])


def preview(row,angles,tmp):
    # Static, local feasibility only. Preserve the actual flange/object transform.
    folder=Path(row["folder"])
    state,=map(json.loads,(folder/"handoff.jsonl").read_bytes().splitlines())
    env=scene(row["input"],tmp)
    tests=[]
    try:
        restore(env,state)
        e=Expert(env,read(Path("configs/g2.json")),lambda *args:None)
        e.q=env.d.qpos[:6].copy()
        offset,basis=e.relative()
        for deg in angles:
            R=yaw(np.radians(180+deg))
            flange=R@basis.T
            try:
                q=e.ik(TARGET-flange@offset,flange)
            except Failure as exc:
                tests.append(dict(deg=deg,error=str(exc)))
                continue
            d=e.tmp
            d.qpos[:6]=q
            d.qpos[-7:-4]=TARGET
            mj.mju_mat2Quat(d.qpos[-4:],R.flatten())
            mj.mj_forward(e.m,d)
            lo,hi=e.m.jnt_range[:6].T
            contacts=[dict(pair=[e.m.geom(int(g)).name for g in c.geom],distance=c.dist,
                           pad_contact=bool(e.allowed_contact(*c.geom))) for c in d.contact]
            tests.append(dict(deg=deg,q=q,margin_rad=min(np.minimum(q-lo,hi-q)),contacts=contacts,
                              unexpected=sum(not c["pad_contact"] for c in contacts)))
    finally:
        env.close()
    return tests


def _protocol(out,stage):
    plan=checked(out)
    revision=Path("workflow/evidence/G8/plan.md")
    require(digest(revision)=="4171c24061aafd184ce5c5fa9758f68bc3b29ed989fdd19c598ca95ecb2c0ec7","revision")
    approved=revision.parent/"plans/3a637d6872812fc22015b4b7a9fb8676c5d4d06634bdab822abb34b1a2312d74.md"
    require(digest(approved)=="3a637d6872812fc22015b4b7a9fb8676c5d4d06634bdab822abb34b1a2312d74","plan")
    spec=approved.read_text(encoding="utf-8-sig").split("## 3.")[1].split("## 4.")[0]
    report=read(stage/"attempts.json")
    groups=read(stage/"episodes.json")
    source_check(out,plan,report,groups,stage)
    require(report["closed"] and report["run"]==plan["run"] and not report["missing"]
            and report["totals"]["completed"]==50 and digest(out/"stream/events.db")==report["db"],"run")
    require(report["rates"]["e2e"]["d"]==50 and report["rates"]["detection"]["d"]==25,"denominators")
    for mode,rows in groups.items():
        exact(read(stage/"summary.json")[mode],distributions(rows),"summary")
    first={}
    for entry in report["attempts"]:
        first.setdefault(entry["case"],entry)
    exact(list(first),plan["cases"],"cases")
    for a,b,case in zip(groups["ACT"],groups["EXPERT"],plan["cases"],strict=True):
        require(a["case"]==b["case"]==case and a["attempt"]==first[case]["attempt"],"pair")
        exact(a["input"],plan["schedule"][case],"seed")
        exact(b["input"],a["input"],"match")
        for i,f in enumerate(a["faces"]):
            ref=(first[case]["A"] or {}).get("faces",[None,None])[i]
            require((f is None)==(ref is None),"capture")
            if f:
                require(f["yaw"]==signed(np.asarray(ref["orientation"]),i+1),"yaw")
    decision=levels([(a["faces"][1] or {}).get("yaw") for a in groups["ACT"]])
    with TemporaryDirectory(dir=out) as tmp:
        ik=preview(groups["EXPERT"][0],decision["primary"]+decision["stress"],tmp)
    result=dict(status="LOCKED_UNTIL_G9_APPROVAL",reservation=digest(RAW/"test-reservation.json"),
                model=SHAS,environment=plan["env"],plan=digest(approved),spec=spec,
                sources={p:digest(Path(p)) for p in ["configs/g8.json","sim/g8_metrics.py","sim/g8_validation.py",
                                                     "tools/check_g8.py",*read(Path("configs/g8.json"))]},
                revision=digest(revision),validation={n:digest((out if n=="registration.json" else stage)/n) for n in ("registration.json","episodes.json","summary.json","attempts.json")},
                seeds=list(range(340000,340100)),counts=[50,25,25],bootstrap=dict(seed=880008,n=10000),
                subset="first 4 per variant by reserved index",selection=decision,static_val00=ik,
                counts_by_condition={"A-0":100,"A-1":12,"A-2":100,"A-3":0,
                    **{k:100 for k in ("B-0","B-1","B-2","B-3a","B-3b","B-4","C-3","AB-1","AB-2")},
                    "C-1":24,"C-2":48,"EXP4-3":84},
                C_commands=[[mm,g] for mm in (0,-5,5) for g in (0,1)])
    previous=Path("artifacts/G8/i01/verified/protocol.json")
    require(digest(previous)=="55b19558064dd1d31eb6e1911880445e7a07ebb2e882229e24660c885fc48759","R1 protocol")
    for key,value in read(previous).items():
        if key not in ("sources","validation"):
            exact(result[key],value,"R1 "+key)
    target=stage/"verified"
    target.mkdir(exist_ok=True)
    write(target/"protocol.json",result)
    print(digest(target/"protocol.json"),canonical(decision),canonical(ik))


def _graph(stage):
    groups=read(stage/"episodes.json")
    summary=read(stage/"summary.json")
    im=Image.new("RGB",(1110,790),"#f4f7fb")
    draw=ImageDraw.Draw(im)
    draw.text((24,14),"VAL 50   /   REPLAY   /   first attempt     |     left-to-right: min, P10, P50, P90, max     |     conditional on measured",fill="#152848")
    fields=["all_min_mm","all_end_mm","approach_min_mm","approach_end_mm","coverage"]
    for f in (1,2):
        fields.extend(f"{f}_{k}" for k in ("position_mm","angle","yaw","rate","pixels","normal"))
    for i,mode in enumerate(("ACT","EXPERT")):
        rows=groups[mode]
        x=24+540*i
        draw.text((x,38),mode+" first   "+str(summary[mode]["failure"]),fill="#142332")
        draw.text((x,56),"End "+str(summary[mode]["terminal"])+"   timeout "+str(summary[mode]["timeout_phase"]),fill="#142332")
        for j,k in enumerate(fields):
            y=84+39*j
            a=summary[mode][k]
            color=("#1255a1","#027766")[i]
            draw.text((x,y),k+f'    n={a["n"]}    missing={a["missing"]}',fill=color)
            if a["p"] is None:
                draw.text((x+300,y),"N/A",fill="#8c4c10")
                continue
            p=a["p"]
            lo,hi=p[0],p[-1]
            def coord(v):
                return x+310+int(185*(v-lo)/(hi-lo)) if hi>lo else x+405
            draw.line((coord(lo),y+6,coord(hi),y+6),fill=color,width=1)
            draw.line((coord(p[1]),y+6,coord(p[3]),y+6),fill=color,width=5)
            draw.line((coord(p[2]),y,coord(p[2]),y+13),fill="#b93b20",width=3)
            draw.text((x,y+14),"   ".join("%.6g"%v for v in p),fill="#203245")
    draw.text((24,758),"Independent scales per row.  1 / 2 = face.   angle, signed yaw and normal in degrees.   rate = visible / projected.   None = no failure.",fill="#152848")
    im.save(stage/"distribution.png")


def _view(out,stage,case):
    groups=read(stage/"episodes.json")
    report=read(stage/"attempts.json")
    require(digest(out/"stream/events.db")==report["db"],"changed stream")
    target=stage/"replay"
    target.mkdir(exist_ok=True)
    def save(mode,row,step,clock,phase,fid,action,capture,pair,run,attempt,event,decision=None):
        hist=row.get("history",{})
        first=hist.get("first") or [{}]
        terminal=hist.get("terminal",{})
        suffix=f"first {row['first_failure']} @ {first[0].get('tick')}    end {terminal.get('status')} @ {terminal.get('ticks')}"
        if not hist.get("first"):
            suffix=f"No recorded failure    end {terminal.get('status')} @ {terminal.get('ticks')}"
        im=Image.new("RGB",(900,410),"#102035")
        pen=ImageDraw.Draw(im)
        for y,line in enumerate([f"REPLAY    {mode}    {case}    {phase}    tick {step}    {clock:.6f} s   /    work                          inspect",
                   f"run {run}   attempt {attempt}",f"frame {fid}",f"action {action}    capture {capture}",
                   f"decision {decision}  Eval only: variant {row['input']['variant']}    {suffix}"]):
            pen.text((12,5+17*y),line,fill="white")
        for i,b in enumerate(pair):
            im.paste(Image.fromarray(rgb(b)),(44+338*i,100))
        pen.text((12,366),"Recorded RGB 256x256. Outcome annotations are offline only. No interpolation.",fill="white")
        pen.text((12,384),str(event),fill="white")
        p=target/f"{case}_{mode}_{step:05d}_{event}.png"
        require(not p.exists(),"duplicate display")
        im.save(p)
        with Image.open(p) as actual:
            for i,buf in enumerate(pair):
                left=44+338*i
                require(np.array_equal(np.asarray(actual.crop((left,100,left+256,356))),rgb(buf)),"display pixels")
        return p.name
    gallery=[]
    a,=[r for r in groups["ACT"] if r["case"]==case]
    b,=[r for r in groups["EXPERT"] if r["case"]==case]
    j=Journal(out/"stream",readonly=True)
    try:
        actions={json.loads(raw)["value"]["meta"]["action_id"] for raw, in j.db.execute(
            "SELECT raw FROM events WHERE json_extract(raw,'$.kind')='action' AND json_extract(raw,'$.attempt')=?",(a["attempt"],))}
        for raw,w,v in j.db.execute("SELECT raw,work,inspect FROM events WHERE work IS NOT NULL ORDER BY id"):
            r=json.loads(raw)
            if r["attempt"]==a["attempt"] and r["kind"] in ("observe","capture"):
                val=r["value"]
                m=val["meta"]
                gallery.append(save("ACT",a,val["step"],val["time"],val["stage"]+" "+val["phase"],m["frame_id"],
                        m["frame_id"] if r["kind"]=="observe" and m["frame_id"] in actions else None,m.get("capture_id"),[w,v],report["run"],r["attempt"],r["id"],m.get("decision_id")))
    finally:
        j.close()
    folder=Path(b["folder"])
    with zipfile.ZipFile(folder/"frames.zip") as z:
        hashes=read(folder/"frame-hashes.json")
        for f in b["faces"]:
            frame=f["id"].rsplit("_face",1)[0]
            pair=[]
            for camera in ("work","inspect"):
                name=frame+"_"+camera+".png"
                buf=z.read(name)
                require(sha(buf)==hashes[name],"replay")
                pair.append(buf)
            gallery.append(save("EXPERT",b,f["tick"],.002*f["tick"],f"capture{f['face']}",frame,None,
                                f["id"],pair,b["run_id"],folder.name,f["face"]))
    page='<meta charset="utf-8"><title>REPLAY</title><img id="frame"><br>'
    page+=f'<input type="range" id="slider" min="0" max="{len(gallery)-1}" value="0" style="width:690px">'
    page+='<script>const names='+canonical(gallery)+';const s=document.getElementById("slider");s.oninput=()=>document.getElementById("frame").src=names[s.value];s.oninput()</script>'
    (target/(case+".html")).write_text(page,encoding="utf8")
    require((target/(case+".html")).read_text(encoding="utf8")==page,"HTML")
    print("staged",case,len(gallery),flush=True)


CASES=("VAL00","VAL01","VAL09","VAL23")


def _files(root):
    return {p.relative_to(root).as_posix():digest(p) for p in root.rglob("*") if p.is_file()}


def _commit(out,stage):
    expected=_files(stage)
    marker=out/"complete.json"
    if marker.exists():
        exact(read(marker),expected,"stale receipt")
        for name,h in expected.items():
            require(digest(out/name)==h,"stale "+name)
        for name in ("replay","verified"):
            exact(_files(out/name),_files(stage/name),"unexpected files")
        return
    # Only a complete receipt authorizes consumption. Never reuse a partial write.
    require(not (out/"complete.part").exists(),"partial receipt")
    for p in stage.iterdir():
        require(not (out/p.name).exists(),"unverified partial "+p.name)
    for p in sorted(stage.iterdir(),key=lambda p:p.name=="replay"):
        p.rename(out/p.name)
    for name,h in expected.items():
        require(digest(out/name)==h,"publish "+name)
    write(marker,expected)


def analyze(out):
    """Regenerate all consumers once, including for stand-alone publication."""
    require(not any(out.glob("incomplete_*")),"previous incomplete publication")
    with owner(),TemporaryDirectory(dir=out,prefix="incomplete_") as tmp:
        stage=Path(tmp)
        marker=out/"complete.json"
        require(not (out/"complete.part").exists(),"partial publication")
        if marker.exists():
            names={"attempts.json","episodes.json","summary.json","measured.json","distribution.png"}
            for folder in ("replay","verified"):
                names.update(folder+"/"+name for name in _files(out/folder))
            exact(read(marker),{n:digest(out/n) for n in names},"changed bundle")
        elif any((out/n).exists() for n in ("attempts.json","episodes.json","summary.json","measured.json",
                                             "distribution.png","replay","verified")):
            require(False,"partial publication")
        if marker.exists():
            exact(read(out/"measured.json"),receipt(out),"measurement receipt")
        _measure(out,stage)
        _protocol(out,stage)
        _graph(stage)
        with Image.open(stage/"distribution.png") as im:
            im.load()
        for case in CASES:
            _view(out,stage,case)
        exact(receipt(out,stage),read(stage/"measured.json"),"changed source")
        _commit(out,stage)
    print("verified bundle",digest(marker))


def view(out,case):
    require(case in CASES,"registered replay")
    analyze(out)


graph=freeze_protocol=analyze
