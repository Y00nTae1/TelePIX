"""G7 single-controller integration and deterministic event validation."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import re

import numpy as np

from sim import g5_rollout as scan, g6_rollout as sort
from sim.g7_act import Client
from sim.env import Environment
from sim.g3_raw import require
from sim.g3_split import digest
from sim.g6_eval import geometry_fields, physical_tick
from sim.g6_start import restore
from sim.g7_inputs import MODELS,SHAS,decision,inspect_pair,pin,saved
from sim.g7_store import canonical,exact,issued,sha,uid,rgb,png
from sim.robot import step


class EndPrefix(Exception):
    """No durable evidence beyond this event."""


class RecordedError(Exception):
    pass


class DecisionClient:
    def __init__(self,python,model,folder):
        self.nonce=uid()
        self.count=0
        self.pool=ThreadPoolExecutor(1)
        self.stderr=(folder/(self.nonce+".err")).open("xb")
        try:
            self.p=subprocess.Popen([str(python),"-B","-u","-m","sim.g7_inputs",self.nonce],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr)
            msg,body=self.pool.submit(scan.receive,self.p.stdout).result(120)
            exact(msg,dict(nonce=self.nonce,sha=SHAS["B"]),"B startup")
            require(not body,"handshake")
            self.handshake=msg
        except BaseException:
            if hasattr(self,"p"):
                self.close(True)
            else:
                self.pool.shutdown()
                self.stderr.close()
            raise

    def exchange(self,pair):
        self.p.stdin.write(pair.tobytes())
        self.p.stdin.flush()
        return scan.receive(self.p.stdout)

    def query(self,pair):
        t=time.perf_counter()
        self.count+=1
        msg,body=self.pool.submit(self.exchange,pair).result(10)
        require(not body,"B response")
        return dict(**msg,seconds=time.perf_counter()-t)

    close=scan.Client.close


def state(env):
    d=env.d
    return dict(tick=env.tick,time=float(d.time),qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),
                ctrl=d.ctrl.tolist(),gap=float(scan.measured(env)[6]))


def final_state(env):
    d=env.d
    return dict(**state(env),act=d.act.tolist(),qfrc_applied=d.qfrc_applied.tolist(),
                qacc_warmstart=d.qacc_warmstart.tolist())


def geometry(env):
    m=scan.physical(env,None,None)
    return {k:m[k].tolist() for k in ("pads","part","flange","qpos")}


def bounds(m,q):
    return bool(np.isfinite(q).all() and (q[:6]>=m.jnt_range[:6,0]).all() and (q[:6]<=m.jnt_range[:6,1]).all())


def valid_delay(t):
    require(type(t) is float and 0<=t<=10,"late response")


# FP32 CPU processor values from the two pinned experiment.stats.action records.
ACTION_STATS = {
    "8a5856bc1bec74523133674f05c5ba8811cbd52e0b5c2f193b8339078b9ec3c1": [
        [
            -0.02169528789818287,
            0.3271249532699585,
            1.8170934915542603,
            0.00046966064837761223,
            0.9971868395805359,
            0.7435874938964844,
            0.5194734334945679
        ],
        [
            0.08001799136400223,
            0.06290055811405182,
            0.16474851965904236,
            0.0001519598299637437,
            0.17930123209953308,
            1.0653190612792969,
            0.08667487651109695
        ]
    ],
    "3876e0614c859a98bdc40a76c5a3e25abb3281a854571a69ea508790ef1670a3": [
        [
            -0.057177986949682236,
            0.3359735906124115,
            1.8559421300888062,
            0.0005322545184753835,
            0.9495583176612854,
            -1.6285367012023926,
            0.5056024193763733
        ],
        [
            0.5226165056228638,
            0.0801059678196907,
            0.07594660669565201,
            0.0001060041249729693,
            0.14954496920108795,
            0.5225752592086792,
            0.06590095907449722
        ]
    ]
}


def check_actions(reply,side):
    for field in ("prediction","actions"):
        v=reply[field]
        require(type(v) is list and len(v)==1 and type(v[0]) is list and len(v[0])==20
                and all(type(row) is list and len(row)==7 and
                        all(type(x) is float and np.isfinite(x) and float(np.float32(x))==x for x in row)
                        for row in v[0]),"FP32 "+field)
    mean,std=np.asarray(ACTION_STATS[SHAS[side]],np.float32)
    raw=np.asarray(reply["prediction"],np.float32)
    exact(reply["actions"],(raw*std+mean).tolist(),"ACT inverse")


class Attempt:
    def __init__(self,journal,begin,root,clients,reader=None,observer=None):
        self.j=journal
        self.begin=begin
        self.key=begin["attempt"]
        self.root=root
        self.clients=clients
        self.reader=reader
        self.live=reader is None
        self.observer=observer
        self.unique=None
        self.env=None
        self.p=None
        self.phase="startup"
        self.side=None
        self.caps=[]
        self.ticks=0
        self.response=None
        self.goal=None
        self.calls=dict(A=0,B=0,C=0)
        self.next_event="startup"
        self.warnings=[]
        self.token=begin["episode"]
        self.queue=[]
        self.error=None
        self.reading_handoff=False
        self.seq=0

    def event(self,name,meta=None,fn=None,pictures=False):
        self.next_event=name
        header=dict(phase=self.phase,stage=self.side,step=self.p and self.p["tick"],
                    time=self.p and self.p["time"],meta=meta)
        if self.live:
            out=fn() if fn else None
            frames=out if pictures else None
            value=dict(**header,data=None if pictures else out)
            self.j.append(self.key,name,value,frames)
            return out if pictures else json.loads(canonical(out))
        record=self.reader.peek()
        if record is None or record[0]["kind"]=="interrupted":
            raise EndPrefix()
        row,frames,blobs=record
        if row["kind"]=="error" and name not in ("error","snapshot","end"):
            raise RecordedError()
        require(row["attempt"]==self.key and row["kind"]==name and (frames is not None)==pictures,name)
        out=row["value"]["data"] if fn and not pictures else None
        exact(row["value"],dict(**header,data=out),name)
        self.reader.take()
        if self.observer:
            self.observer(row,blobs)
        return frames if pictures else out

    def load(self,side):
        self.side=side
        self.phase="startup"
        self.event("load",dict(checkpoint=SHAS[side],model=MODELS[side].as_posix()))
        def start():
            new=side not in self.clients
            if new:
                pin(MODELS[side])
                python=Path(self.begin["python"])
                if not python.is_file():
                    raise FileNotFoundError(str(python))
                client={"A":Client,"B":DecisionClient,"C":Client}[side](python,MODELS[side],self.root)
                self.clients[side]=client
            c=self.clients[side]
            return dict(created=new,handshake=c.handshake,pid=c.p.pid,count=c.count)
        worker=self.event("ready",fn=start)
        h=worker["handshake"]
        require(issued(h["nonce"]) and type(worker["pid"]) is int and worker["pid"]>0,"worker")
        target=dict(nonce=h["nonce"],sha=SHAS[side])
        if side!="B":
            g=5 if side=="A" else 6
            target.update(protocol=(scan if g==5 else sort).PROTOCOL,config=digest(Path(f"configs/g{g}.json")))
            if g==6:
                sort.action_stats(h)
                target["action_stats"]=ACTION_STATS[SHAS[side]]
        exact(h,target,"handshake")
        if not self.live:
            new=side not in self.clients
            if new:
                if self.unique:
                    self.unique(h["nonce"])
                require(worker["pid"]!=self.begin["pid"],"worker PID")
                require((self.root/(h["nonce"]+".err")).is_file(),"worker stderr")
                self.clients[side]=dict(pid=worker["pid"],handshake=h,count=0)
            exact(worker,dict(created=new,**self.clients[side]),"worker reuse")
        self.handshake=h
        self.seq=worker["count"]

    def query(self,frames,q,reset):
        side=self.side
        module=scan if side=="A" else sort
        self.seq+=1
        tick=self.p["tick"]
        h=dict(nonce=self.handshake["nonce"],episode=self.token,seq=self.seq,step=tick,reset=reset,
               hash=sha(module.encode(frames,q)))
        self.event("request",h)
        reply=self.event("chunk",fn=lambda:self.clients[side].query(self.token,tick,frames,q,reset))
        valid_delay(reply["seconds"])
        check_actions(reply,side)
        msg=module.checked(({k:v for k,v in reply.items() if k!="seconds"},b""),h)
        exact(msg["request"],h,"request")
        if not self.live:
            self.clients[side]["count"]+=1
        self.calls[side]+=1
        self.queue=list(enumerate(msg["actions"][0][:4]))

    def apply(self,y,fid):
        env=self.env
        d=env.d
        ticks=[]
        try:
            for _ in range(25):
                require(self.clients[self.side].p.poll() is None,"ACT disconnected")
                ctrl,bias,t=d.ctrl.copy(),d.qfrc_bias[:6].copy(),d.time
                try:
                    step(env.m,d,y[:6],y[6],n=1)
                finally:
                    if d.time>t:
                        env.tick+=1
                        ticks.append(dict(**scan.physical(env,ctrl,bias),action_id=fid))
                require(bounds(env.m,d.qpos) and np.isfinite(d.qvel).all() and not d.warning.number.any(),"safety")
        except Exception as e:
            return dict(ticks=ticks,fault=repr(e),trace=traceback.format_exc())
        return dict(ticks=ticks,fault=None,trace=None)

    def control(self,first=None):
        a=self.side=="A"
        self.phase="settle" if a else "sort"
        fsm=scan.Transition()
        count=stable=0
        reset=True
        require(not self.queue,"queue leakage")
        while True:
            p=self.p
            tick=p["tick"]
            fid=f"{self.token}_{tick}"
            q=list(p["qpos"][:6])+[p["gap"]]
            if not a:
                q=sort.condition(q,self.goal).tolist()
            frames=self.event("observe",dict(frame_id=fid,q=q,ctrl=p["ctrl"],decision_id=self.token if not a else None),
                              lambda:first if first is not None else self.env.images(),True)
            if first is not None:
                require(np.array_equal(first,frames),"handoff changed")
                first=None
            if not self.queue:
                self.query(frames,q,reset)
                reset=False
            offset,target=self.queue.pop(0)
            y=np.asarray(target)
            self.event("action",dict(action_id=fid,target=target,seq=self.seq,offset=offset))
            if not scan.allowed(self.env.m,y):
                return "OUT_OF_RANGE"
            result=self.event("physics",fn=lambda:self.apply(y,fid))
            require(set(result)=={"ticks","fault","trace"} and len(result["ticks"])<=25,"ticks")
            for t in result["ticks"]:
                if not self.live:
                    physical_tick(t,self.p,y,fid)
                    require(bounds(self.env.m,np.array(t["qpos"])),"joint range")
                self.p=t
                self.ticks+=1
            if result["fault"] is not None:
                import ast
                call=ast.parse(result["fault"],mode="eval").body
                require(isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and not call.keywords,"fault")
                args=[ast.literal_eval(arg) for arg in call.args]
                name=call.func.id
                message=str((KeyError if name=="KeyError" else Exception)(*args))
                require(result["trace"].startswith("Traceback (most recent call last):")
                        and result["trace"].endswith(name+(": "+message if message else "")+"\n"),"fault trace")
                raise RuntimeError(result["fault"])
            require(len(result["ticks"])==25 and result["trace"] is None,"short action")
            v=float(max(abs(x) for x in self.p["qvel"][:6]))
            err=float(max(abs(y[:6]-self.p["qpos"][:6])))
            gap=float(self.p["gap"])
            count+=1
            if a:
                event=fsm.advance(v,err,gap)
                nxt=fsm.phase
            else:
                stable,status=sort.advance(stable,v,err,gap,count)
                nxt="sort" if status=="RUNNING" else status
                event=dict(stable=stable,count=count,velocity=v,error=err,gap=gap,next_phase=nxt)
            changed=nxt!=self.phase
            self.event("transition",dict(event=event,discarded=len(self.queue) if changed else 0))
            if changed:
                self.queue.clear()
                reset=True
                if (self.phase,nxt) in (("capture1","rotate"),("capture2","SCAN_ENDED")):
                    self.capture(len(self.caps)+1,self.p["tick"],self.p["time"])
                self.phase=nxt
                if nxt not in (*scan.PHASES,"sort"):
                    return nxt

    def capture(self,face,tick,clock,stored=None):
        meta=dict(face=face,capture_id=f"{self.token}_{tick}_face{face}",frame_id=f"{self.token}_{tick}",
                  source="REPLAY EXPERT" if stored is not None else "ACT",step=tick,time=clock)
        pair=self.event("capture",meta,lambda:stored if stored is not None else self.env.images(),True)
        if stored is not None:
            require(np.array_equal(stored,pair),"source order")
        self.caps.append((face,tick,pair))

    def connect(self):
        p=self.p
        require(.035<=p["gap"]<=.045,"not held")
        pair=inspect_pair(self.caps,p["tick"])
        self.next_event="handoff"
        initial=geometry(self.env) if self.live else None
        origin=self.event("handoff",dict(q=p["qpos"][:6],gap=p["gap"],ctrl=p["ctrl"]),lambda:initial)
        geometry_fields(origin)
        exact(origin["qpos"],p["qpos"],"handoff position")
        if not self.live:
            expected={k:p[k] for k in origin} if "pads" in p else geometry(self.env)
            exact(origin,expected,"handoff geometry")
        if not self.live and self.reader.peek() and self.reader.peek()[0]["kind"]=="error":
            # A handoff validation failure precedes B startup, and must stay attributed here.
            err=self.reader.peek()[0]["value"]
            if err["meta"]["position"]=="handoff":
                require(err["phase"]==self.phase and err["stage"]==self.side,"handoff error identity")
                raise RecordedError()
        self.load("B")
        self.phase="inspect"
        h=dict(nonce=self.handshake["nonce"],sha=sha(pair.tobytes()))
        self.event("B_request",dict(**h,mask=[True,True],episode=self.token,seq=1,step=p["tick"]))
        reply=self.event("B_result",fn=lambda:self.clients["B"].query(pair))
        result=reply["result"]
        valid_delay(reply["seconds"])
        exact(reply,dict(**h,seconds=reply["seconds"],result=result),"B reply")
        z=result["logit"]
        goal=decision(z)
        exact(result,dict(logit=z,defect=bool(goal),score=result["score"],status="PUBLISHED"),"B result")
        require(type(result["score"]) is float and abs(float(np.exp(-np.logaddexp(0.,-z)))-result["score"])<1e-6,"score")
        self.calls["B"]+=1
        self.response=result
        self.event("decision",dict(decision_id=self.token,threshold=.5,**result))
        self.event("goal",dict(decision_id=self.token,goal=goal,onehot=[1-goal,goal]))
        self.goal=goal
        self.load("C")
        if self.live:
            self.reading_handoff=True
            current=state(self.env)
            self.reading_handoff=False
            exact(current,{k:p[k] for k in ("tick","time","qpos","qvel","ctrl","gap")},"moved during decision")
        else:
            row=self.reader.peek()
            if row and row[0]["kind"]=="error" and row[0]["value"]["phase"]=="startup":
                self.reading_handoff=True
                raise RecordedError()
        return self.control(self.caps[-1][2])

    def initializing(self,name):
        self.next_event=name
        if not self.live:
            row=self.reader.peek()
            if row is None or row[0]["kind"]=="interrupted":
                raise EndPrefix()
            if row[0]["kind"]=="error" and row[0]["value"]["step"] is None:
                raise RecordedError()

    def run_body(self):
        case=self.begin["case"]
        x=self.begin["input"]
        if "pair" in x:
            self.phase="restore"
            self.initializing("restored")
            row,pairs=saved(x["pair"])
            self.env,start=restore(row,self.root)
            exact(start,row["start"],"G6 restore")
            self.p=state(self.env)
            self.event("restored",dict(origin=row["origin"],state=self.p,start=start))
            frames=self.event("render",fn=self.env.images,pictures=True)
            self.event("pixel_delta",[int(np.count_nonzero(a!=b)) for a,b in zip(frames,pairs[-1][2])])
            for i,(tick,clock,images) in enumerate(pairs,1):
                self.capture(i,tick,clock,images)
        else:
            self.load("A")
            self.phase="initialization"
            self.initializing("context")
            self.env=Environment("configs/g1.json",self.root,variant=x["variant"],seed=x["seed"],
                                 placement=tuple(x[k] for k in ("x","y","yaw")))
            self.p=state(self.env)
            self.event("context",dict(state=self.p,seed=x["seed"]))
            status=self.control()
            if status!="SCAN_ENDED":
                return status
        return self.connect()

    def execute(self):
        try:
            try:
                status=self.run_body()
            except (EndPrefix,KeyboardInterrupt):
                raise
            except Exception as exc:
                if not self.live and not isinstance(exc,RecordedError):
                    if not (isinstance(exc,RuntimeError) and self.next_event=="physics"):
                        raise
                pos=self.next_event
                if self.live:
                    info=dict(exception=type(exc).__name__,message=str(exc),trace=traceback.format_exc())
                self.error=self.event("error",dict(position=pos,discarded=len(self.queue)),lambda:info)
                e=self.error
                require(set(e)=={"exception","message","trace"} and
                        e["trace"].startswith("Traceback (most recent call last):\n  File ") and
                        e["trace"].endswith("\n"+e["exception"]+(": "+e["message"] if e["message"] else "")+"\n"),"exception")
                require(type(e["message"]) is str and e["exception"].isidentifier()
                        and "in execute" in e["trace"],"exception source")
                if self.side=="C":
                    # Distinguish the two ready boundaries even in the original
                    # writer, whose state read was nested inside exact().
                    sources=re.findall(r'^  File ".*?", line \d+, in connect\n    ([^\n]+)',e["trace"],re.M)
                    read=len(sources)==1 and (sources[0]=="current=state(self.env)" or
                        sources[0].startswith("exact(state(self.env),") and
                        re.search(r'in connect\n    exact\(state\(self.env\),[^\n]*\n +\^+\n  File ',e["trace"]) is not None)
                    require(read==self.reading_handoff,"state read source")
                    if pos=="ready" and not read:
                        require(sources==['self.load("C")'] and "in load\n    worker=self.event(" in e["trace"],"ready source")
                    if pos=="observe":
                        require("in control\n    frames=self.event(" in e["trace"],"observation source")
                    if read:
                        require(pos=="ready" and "in exact\n" not in e["trace"]
                                and e["exception"] not in ("KeyboardInterrupt","SystemExit","GeneratorExit"),
                                "state read exception")
                if not self.reading_handoff and ((pos=="ready" and e["exception"]=="FileNotFoundError" and not
                        any(x in e["trace"] for x in ("pin(MODELS[side])","subprocess.py","g7_act.py", "self.stderr="))) or "raise FileNotFoundError(str(python))" in e["trace"]):
                    require(pos=="ready" and self.side not in self.clients and e["exception"]=="FileNotFoundError"
                            and e["message"]==self.begin["python"],"ML executable")
                if not self.live and isinstance(exc,RuntimeError):
                    require(e["exception"]=="RuntimeError" and e["message"]==str(exc),"physics exception")
                status="SYSTEM_ERROR"
            discarded=len(self.queue)
            self.queue.clear()
            if self.p is not None:
                snap=self.event("snapshot",fn=lambda:final_state(self.env))
                p=self.p
                exact(snap,{**{k:p[k] for k in ("tick","time","qpos","qvel","ctrl","gap")},
                            "act":[],"qfrc_applied":list(p.get("applied",[0.]*6))+[0.]*14,
                            "qacc_warmstart":snap["qacc_warmstart"]},"snapshot")
                require(len(snap["qacc_warmstart"])==20 and all(type(z) is float for z in snap["qacc_warmstart"]),"warmstart")
            summary=dict(status=status,ticks=self.ticks,calls=self.calls,goal=self.goal,decision=self.response,
                         captures=len(self.caps),discarded=discarded)
            self.event("end",summary)
            return summary
        finally:
            if self.env:
                self.env.close()
