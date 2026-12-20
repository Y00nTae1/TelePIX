"""G7's actual ACT path and isolated G2, repeat, decision and paired Sort controls."""
import json
from pathlib import Path
import traceback

import mujoco as mj
import numpy as np

from sim.expert import Expert,Failure,yaw
from sim.g5_rollout import physical
from sim.g6_eval import physical_tick
from sim.g7_inputs import SHAS,read,decision
from sim.g7_store import canonical,exact,require,sha,issued
from sim.g7_run import Attempt,state,geometry,valid_delay,EndPrefix,RecordedError
from sim.g8_metrics import scene
from sim.g9_decision import Inspector
from sim.robot import step

SPEC=mj.mjtState.mjSTATE_INTEGRATION


def integration(env):
    a=np.empty(mj.mj_stateSize(env.m,SPEC))
    mj.mj_getState(env.m,env.d,a,SPEC)
    return a.tolist()


def snapshot(env):
    return dict(state=state(env),integration=integration(env),geometry=geometry(env),
                applied=env.d.qfrc_applied[:6].tolist())


def reset(env,s):
    mj.mj_setState(env.m,env.d,np.array(s["integration"]),SPEC)
    env.tick=s["state"]["tick"]
    mj.mj_forward(env.m,env.d)
    # mj_forward may replace solver warmstart. Preserve the captured integrator.
    mj.mj_setState(env.m,env.d,np.array(s["integration"]),SPEC)
    exact(snapshot(env),s,"restored integrator")
    return dict(**s["state"],applied=s["applied"])


def frame_key(pair):
    return [sha(a.tobytes()) for a in pair]


class Trajectory(Expert):
    """Save the pre-intervention state once, including the Expert phase clock."""
    def carry(self,p,R,n=14):
        if self.phase=="rotate" and np.array_equal(R,yaw(np.pi)):
            self.save("rotate")
        yield from super().carry(p,R,n)

    def capture(self,face,target):
        if face==2:
            self.save("offset")
        yield from super().capture(face,target)

    def suffix(self,mm,deg):
        self.phase="rotate"
        target=self.inspect+[0,mm/1000,0]
        yield from super().carry(target,yaw(np.pi+np.deg2rad(deg)),14 if mm else 24)
        self.phase="capture2"
        yield from super().capture(2,target)


def sources(kind,base):
    if kind=="single1":
        return ("face1",None)
    if kind=="single2":
        return (None,"face2")
    if kind.startswith("double"):
        return ("face"+kind[-1],"repeat"+kind[-1])
    return ("face1",base if base!="expert" else "face2")


def needs(task):
    k=task["kind"]
    if k=="mm":
        return ["offset","face1"]
    if k=="deg":
        return ["rotate","face1"]
    if k=="sort":
        return ["end:"+task["base"]]
    if k.startswith("repeat"):
        return ["face"+k[-1]]
    if k in ("act","expert"):
        return []
    return [s for s in sources(k,task.get("base","expert")) if s]


class Trial(Attempt):
    """While reading, consume measured states only. No policy or physics rollouts."""
    def __init__(self,*args,cache,**kwargs):
        super().__init__(*args,**kwargs)
        self.task=self.begin["task"]
        self.kind=self.task["kind"]
        self.x=self.begin["input"]
        self.cache=cache
        self.saved={}
        self.rgb_chain=""
        self.last_phase=None

    def event(self,name,meta=None,fn=None,pictures=False):
        if name=="end":
            meta=dict(meta,camera_trace=self.rgb_chain)
        out=super().event(name,meta,fn,pictures)
        if pictures:
            identity=dict(episode=self.token,attempt=self.key,kind=name,metadata=meta,
                          work_inspect=frame_key(out),previous=self.rgb_chain)
            self.rgb_chain=sha(canonical(identity).encode())
        return out

    def run_body(self):
        if self.kind=="act":
            return super().run_body()
        if self.kind=="sort":
            return self.sort()
        if self.kind in ("expert","mm","deg") or self.kind.startswith("repeat"):
            return self.motion()
        return self.inspect()

    def setup(self,s=None):
        self.phase="initialization" if s is None else "restore"
        self.initializing("origin")
        self.env=scene(self.x,self.root)
        self.p=reset(self.env,s) if s else state(self.env)
        self.event("origin",snapshot(self.env))

    def sort(self):
        origin=self.cache["end:"+self.task["base"]]
        self.setup(origin["snapshot"])
        self.goal=self.task["goal"]
        self.event("handoff",dict(goal=self.goal,origin=origin["id"],rgb=frame_key(origin["pair"]),
                                  geometry=geometry(self.env),empty_queue=not self.queue))
        return self.connect(origin["pair"])

    def inspect(self):
        self.side="B"
        self.phase="inspect"
        names=sources(self.kind,self.task.get("base","expert"))
        slots=[self.cache[n] if n else None for n in names]
        mask="".join("1" if n else "0" for n in names)
        pair=np.stack([s["pair"][1] if s else np.zeros((256,256,3),np.uint8) for s in slots])
        require(all(s is None or pair[i].any() for i,s in enumerate(slots)),"empty input")
        require(len({s["id"] for s in slots if s})==sum(bool(s) for s in slots),"copied observation")
        self.event("load",dict(checkpoint=SHAS["B"]))
        fresh="inspect" not in self.clients
        def start():
            if fresh:
                self.clients["inspect"]=Inspector(self.begin["python"],self.root)
            c=self.clients["inspect"]
            return dict(pid=c.p.pid,nonce=c.nonce,count=c.count,created=fresh)
        w=self.event("ready",fn=start)
        require(issued(w["nonce"]) and type(w["pid"]) is int and w["pid"]>0,"worker")
        if not self.live:
            if fresh:
                self.unique(w["nonce"])
                require((self.root/(w["nonce"]+".err")).is_file(),"stderr")
                self.clients["inspect"]=dict(pid=w["pid"],nonce=w["nonce"],count=0)
            exact(w,dict(**self.clients["inspect"],created=fresh),"worker count")
            self.clients["inspect"]["count"]+=1
        h=dict(nonce=w["nonce"],seq=w["count"]+1,sha=sha(pair.tobytes()),mask=[bool(n) for n in names])
        self.event("B_request",dict(**h,slots=[s["id"] if s else None for s in slots],rgb=frame_key(pair)))
        reply=self.event("B_result",fn=lambda:self.clients["inspect"].ask(mask,pair))
        valid_delay(reply["seconds"])
        result=reply["result"]
        exact(reply,dict(**h,result=result,seconds=reply["seconds"]),"response")
        z=result["logit"]
        exact(result,dict(logit=z,score=result["score"],defect=bool(decision(z)),
                          status="PUBLISHED" if mask=="11" else "INCOMPLETE"),"B")
        require(type(result["score"]) is float and abs(result["score"]-np.exp(-np.logaddexp(0.,-z)))<1e-6,"sigmoid")
        self.calls["B"]=1
        self.response=result
        self.event("decision",dict(decision_id=self.token,threshold=.5,**result))
        return "MEASURED"

    def save(self,tag,**payload):
        snap=snapshot(self.env)
        self.event("branch",dict(tag=tag,snapshot=snap,**payload))
        self.saved[tag]=dict(id=self.token+"_"+tag,snapshot=snap,**payload)

    def photo(self,face,target):
        tick=self.env.tick
        repeat=self.kind.startswith("repeat")
        name=self.kind if repeat else "face"+str(face) if self.kind=="expert" else self.task["key"]
        fid=f"{self.token}_{tick}"
        cid=f"{fid}_face{face}"
        snap=snapshot(self.env)
        meta=dict(face=face,frame_id=fid,capture_id=cid,step=tick,time=self.p["time"],snapshot=snap,
                  target=target,hold=self.last_command)
        pair=self.event("capture",meta,self.env.images,True)
        require(len(pair)==2 and all(f.any() and f.dtype==np.uint8 and f.shape==(256,256,3) for f in pair),"capture")
        self.saved[name]=dict(id=cid,snapshot=snap,pair=pair,hold=self.last_command)
        self.caps.append((face,tick,pair))
        return True

    def motion(self):
        self.side="EXPERT"
        e=None
        if self.kind.startswith("repeat"):
            face=int(self.kind[-1])
            source=self.cache[f"face{face}"]
            self.setup(source["snapshot"])
            self.phase=self.kind
            self.advance(source["hold"],None)
            self.photo(face,None)
            exact(source["snapshot"]["state"]["tick"]+25,self.p["tick"],"repeat timing")
            return "REPEATED"
        fork=self.cache[{"mm":"offset","deg":"rotate"}[self.kind]] if self.kind!="expert" else None
        self.setup(fork["snapshot"] if fork else None)
        e=Trajectory(self.env,read(Path("configs/g2.json")),self.emit)
        e.skip_close=False
        e.second_offset=0.
        e.capture_frame=self.photo
        def save(tag):
            self.save(tag,arm={k:getattr(e,k) for k in ("q","closure","basis","offset","start","phase_tick","env_phase","loss")})
        e.save=save
        if fork:
            for k,v in fork["arm"].items():
                setattr(e,k,np.array(v) if k in ("q","basis","offset","start") else v)
            e.grip_offset,e.grip_basis,e.held=e.offset,e.basis,True
            seq=e.suffix(self.task.get("mm",0),self.task.get("deg",0))
        else:
            seq=e.sequence("E",None)
        try:
            for q,c in seq:
                self.phase=e.phase
                self.advance([*map(float,q),float(c)],e)
        except Failure as exc:
            self.phase=e.phase
            self.event("physical_failure",dict(reason=str(exc)))
            return "PHYSICAL_FAILURE"
        require(self.caps and self.caps[-1][0]==2,"incomplete inspection")
        key=self.task["key"]
        self.saved["end:"+key]=self.saved["face2" if not fork else key]
        return "SCAN_ENDED"

    def emit(self,name,fields):
        if name!="contact":
            self.event("expert_trace",dict(name=name,fields=fields))

    def advance(self,command,e):
        self.last_command=command
        y=np.array(command)
        fid=f"{self.token}_{self.env.tick}"
        if self.last_phase!=self.phase:
            self.event("phase_frame",dict(frame_id=fid),self.env.images,True)
            self.last_phase=self.phase
        self.event("action",dict(action_id=fid,target=command))
        def perform():
            env=self.env
            d=env.d
            ticks=[]
            try:
                for _ in range(25):
                    ctrl,bias,t=d.ctrl.copy(),d.qfrc_bias[:6].copy(),d.time
                    try:
                        step(env.m,d,y[:6],y[6],n=1)
                    finally:
                        if d.time>t:
                            env.tick+=1
                            ticks.append(dict(**physical(env,ctrl,bias),action_id=fid))
                    if e:
                        e.observe()
            except Failure as exc:
                return dict(ticks=ticks,failure=str(exc),fault=None)
            except Exception:
                return dict(ticks=ticks,failure=None,fault=traceback.format_exc())
            return dict(ticks=ticks,failure=None,fault=None)
        result=self.event("physics",fn=perform)
        require(set(result)=={"ticks","failure","fault"} and len(result["ticks"])<=25,"physics")
        for t in result["ticks"]:
            if not self.live:
                physical_tick(t,self.p,y,fid)
            self.p=t
            self.ticks+=1
        if result["ticks"]:
            # Each action stores the full integrator for exact branch reconstruction.
            s=self.event("integrator",fn=lambda:snapshot(self.env))
            if not self.live:
                reset(self.env,s)
                exact(s["state"],{k:self.p[k] for k in s["state"]},"state")
                exact(s["geometry"],{k:self.p[k] for k in s["geometry"]},"geometry")
                exact(s["applied"],self.p["applied"],"applied")
                if e:
                    for t in result["ticks"]:
                        e.support[:]=0
                        e.table_contact=False
                        for a,b,f in t["contacts"]:
                            if e.m.geom_bodyid[a]==e.part:
                                a,b=b,a
                            if e.m.geom_bodyid[b]==e.part:
                                if a in e.padids:
                                    e.support[e.padids[a]]+=f
                                if a==e.table:
                                    e.table_contact=True
                        if e.held:
                            e.loss=e.loss+1 if min(e.support)<=0 else 0
                            if e.phase=="grasp":
                                e.lift_ticks=e.lift_ticks+1 if t["qpos"][-5]-e.start[2]>=.05 and not e.table_contact else 0
        if result["fault"]:
            raise RuntimeError(result["fault"])
        if result["failure"]:
            raise Failure(result["failure"])
        require(len(result["ticks"])==25,"incomplete physics")


class SortTrial(Trial):
    def connect(self,frames):
        self.load("C")
        return self.control(frames)


def factory(v):
    return SortTrial if v["task"]["kind"]=="sort" else Trial
