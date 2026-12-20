"""Read-only evaluation. No policy imports data from this module."""
from collections import Counter
from pathlib import Path
import json
import numpy as np

from sim import g8_metrics as g
from sim.expert_evaluation import optical_quality
from sim.g6_eval import placement
from sim.g7_store import canonical,exact,require,sha
from sim.g3_placement import PADS
from sim.g9_trials import reset


def sort_score(ticks,initial,target,variant,status):
    r=placement(ticks,initial,target,variant)
    ok=bool(status=="SORT_ENDED" and r["stable"]>=250 and r["opened"] and r["release"]
            and not r["collision"] and not r["drop"])
    return dict(**r,success=ok)


def optics(x,tmp,photo,ticks):
    f=photo["face"]
    seq=ticks[-125:]
    require(len(seq)==125 and seq[-1]["tick"]==photo["step"],"photo time")
    env=g.scene(x,tmp)
    try:
        g.restore(env,seq[-1])
        vel=np.array([p["qvel"][-6:] for p in seq]).reshape(125,2,3)
        ref=optical_quality(env,f,g.TARGET,np.linalg.norm(vel,axis=2))
        o=g.optics(env,f,seq,ref)
        eye=env.d.camera("inspect").xpos
        return dict(**o,id=photo["capture_id"],pose=ref["pose"],orientation=ref["orientation"],
                    range_m=float(np.linalg.norm(ref["pose"]-eye)),support=support(seq[-1]))
    finally:
        env.close()


def support(p):
    forces=[0.,0.]
    for a,b,f in p["contacts"]:
        if a>=67:
            a,b=b,a
        if a in PADS and b>=67:
            forces[PADS[a]]+=f
    return forces


def chain(d,x,tmp,summary,scan,sort,correct):
    # Use the G8 tick-wise chronology including observations before transition.
    # Successful terminations are retained in terminal, not in the failure list.
    h=g.chronology(d,dict(A=scan,C=sort,correct=correct,progress=d.get("progress"),summary=summary,e2e=False),x,tmp)
    events=[e for e in h["events"] if e["kind"] not in ("SCAN_ENDED","SORT_ENDED","REPEATED","MEASURED")]
    first=events[:1]
    if first:
        first=[e for e in events if (e["row"],e["tick"])==(events[0]["row"],events[0]["tick"])]
    return dict(h,events=events,first=first)


def empty():
    return dict(ticks=[],sort=[],sources={"A":[],"C":[]},photo_sources=[],failures=[],photos=[],frames=[])


class Observer:
    def __init__(self,tmp):
        self.tmp=tmp
        self.results=[]
        self.base=None
        self.initial={}
        self.pairs={}

    def start(self,v):
        self.v=v
        self.d=empty()
        self.task=v["task"]
        self.kind=self.task["kind"]
        if self.kind=="act":
            self.proj=g.ValProjection(self.tmp)

    def __call__(self,row,blobs):
        k=row["kind"]
        v=row["value"]
        obj,m=v["data"],v["meta"]
        d=self.d
        stage=v["stage"]
        src=dict(row=row["id"],stage=stage,phase=v["phase"],tick=v["step"])
        if self.kind=="act":
            self.proj(row,blobs)
            d=self.d=self.proj.by_id[row["attempt"]]
            for name,default in empty().items():
                d.setdefault(name,default)
        else:
            d["last"]=src
            if k=="origin":
                d["origin"]=m
            if k=="action":
                d["action"]=m["action_id"]
                d.setdefault("first_action",m)
            if k=="physics":
                src["action"]=d["action"]
                ticks=obj["ticks"]
                d["sort" if stage=="C" else "ticks"].extend(ticks)
                d["sources"]["C" if stage=="C" else "A"].extend([src]*len(ticks))
                if obj["fault"]:
                    d["failures"].append((dict(src,tick=ticks[-1]["tick"] if ticks else src["tick"]),"physics_fault",obj["fault"]))
            if k=="handoff":
                d["handoff"]=m
            if k=="request":
                d.setdefault("first_request",m)
            if k=="capture":
                d["photo_sources"].append(src)
            if k in ("error","physical_failure"):
                d["failures"].append((src,"SYSTEM_ERROR" if k=="error" else "PHYSICAL_FAILURE",v))
            if k=="branch":
                d.setdefault("forks",{})[m["tag"]]=m["snapshot"]["state"]["tick"]
            if k=="transition" and m["event"]["next_phase"]=="TIMEOUT":
                d["failures"].append((src,"TIMEOUT",m))
        if k=="transition" and m["event"]["next_phase"]=="LOST":
            d["failures"].append((src,"LOST",m))
        if k=="B_request":
            d["B_input"]=m
        if k=="B_result":
            d["B_result"]=obj["result"]
        if k=="goal":
            d["goal"]=m["goal"]
        if k=="capture":
            d["photos"].append(m)
        if k=="context":
            d["context"]=m["state"]
        if k=="observe" and stage=="C":
            d.setdefault("first_C",dict(tick=v["step"],time=v["time"],q=m["q"],ctrl=m["ctrl"],images=row["images"]))
        if k=="action" and stage=="C":
            d.setdefault("open_command",None)
            if not d["open_command"] and m["target"][6]<=.55125:
                d["open_command"]=dict(step=v["step"],action=m)
        if row["images"]:
            d["frames"].append(dict(id=row["id"],attempt=row["attempt"],kind=k,images=row["images"],step=v["step"],time=v["time"],
                                     frame=m["frame_id"],stage=stage,phase=v["phase"],capture=m.get("capture_id"),
                                     action=m["frame_id"] if k=="observe" else None,decision=m.get("decision_id")))
        if k=="end":
            d["end"]=dict(src,time=v["time"])

    def finish(self,item):
        d=self.d
        k=self.kind
        x=self.v["input"]
        i=x["index"]
        summary=item["summary"]
        status=summary["status"]
        complete=status not in ("INTERRUPTED","SYSTEM_ERROR")
        entry=dict(input=x,dependencies=self.v["dependencies"],ordinal=self.v["ordinal"],frames=d["frames"],
                   start=d.get("context",d.get("origin")),end=d.get("end"),calls=summary["calls"],
                   request=d.get("B_input"),decision=d.get("B_result"),goal=summary["goal"],faces=[None,None],
                   A=None,C=None,label_bin=None,final=False,e2e=False,correct=None,reasons=[])
        if entry["decision"]:
            entry["correct"]=entry["decision"]["defect"]==bool(x["variant"])
        require(summary["ticks"]==len(d["ticks"])+len(d["sort"]),"measured physical denominator")
        if d["sort"]:
            goal=summary["goal"]
            origin=d["origin"] if k=="act" else d["handoff"]["geometry"]
            label=int(x["variant"]!=0)
            entry["C"]=sort_score(d["sort"],origin,goal,x["variant"],status)
            entry["label_bin"]=entry["C"] if goal==label else sort_score(d["sort"],origin,label,x["variant"],status)
            entry["final"]=entry["label_bin"]["success"]
            entry["opening"]=d.get("open_command")
            entry["first_C"]=d.get("first_C")
            if not entry["C"]["success"]:
                entry["reasons"].append("F09" if entry["C"]["drop"] else "F08")
        if k=="sort":
            entry.update(first_action=d.get("first_action"),first_request=d.get("first_request"),
                         handoff=d.get("handoff"),first_C=d.get("first_C"))
            key=(i,self.task["base"])
            if d.get("first_C"):
                first=d["first_C"]
                goal=self.task["goal"]
                exact(first["q"][-2:],[float(1-goal),float(goal)],"Sort condition")
                match=dict(first,q=first["q"][:-2],start=d["origin"])
                if key in self.pairs:
                    exact(match,self.pairs[key],"paired start")
                self.pairs[key]=match
        if k=="act":
            if d.get("context"):
                self.initial[i]=d["context"]
            if d.get("cycles"):
                last=d["cycles"][-1].get("event",{}).get("next_phase")
                partial=not complete and last not in ("SCAN_ENDED","TIMEOUT","LOST")
                a,_=self.proj.scan(item["attempt"],x,partial)
                entry["A"]=a
                entry["reasons"]+=a["reasons"] if a else []
                entry["transitions"]=g.residuals(d)
                entry["e2e"]=bool(a and a["success"] and entry["correct"] and entry["C"] and entry["C"]["success"])
            entry["progress"]=d.get("progress")
        if k=="expert" and d.get("origin"):
            if i in self.initial:
                exact(d["origin"]["state"],self.initial[i],"EXP1 initial")
            self.base=d
        if k in ("deg","mm") and d.get("origin"):
            tag="rotate" if k=="deg" else "offset"
            t=self.base["forks"][tag]
            require(t==d["origin"]["state"]["tick"],"branch tick")
            d["ticks"]=self.base["ticks"][:t]+d["ticks"]
            d["sources"]["A"]=self.base["sources"]["A"][:t]+d["sources"]["A"]
            for field in ("photos","photo_sources"):
                d[field]=self.base[field][:1]+d[field]
            entry["frames"]=[f for f in self.base["frames"] if f["step"]<t]+entry["frames"]
            entry["prefix_ticks"]=t
        if k.startswith("repeat") and d.get("origin"):
            t=d["origin"]["state"]["tick"]
            first=int(k[-1])-1
            before=self.base["ticks"][t-1]
            window=self.base["ticks"][t-100:t]+d["ticks"]
            entry["repeat"]=dict(start=t,additional=len(d["ticks"]),support=[support(p) for p in d["ticks"]],
                delta_m=np.subtract(window[-1]["qpos"][-7:-4],before["qpos"][-7:-4]),
                equal_pixels=[a==b for a,b in zip([f for f in self.base["frames"] if f["capture"]][first]["images"],d["frames"][-1]["images"])] if d["photos"] else None)
            for tick in d["ticks"]:
                if min(support(tick))<=0:
                    entry["repeat"].setdefault("loss",tick["tick"])
                for a,b,force in tick["contacts"]:
                    if not ((a in PADS and b>=67) or (b in PADS and a>=67)):
                        entry["repeat"].setdefault("collision",tick["tick"])
            if d["photos"]:
                entry["faces"][first]=optics(x,self.tmp,d["photos"][0],window)
        elif k in ("act","expert","deg","mm"):
            for p in d["photos"]:
                t=p["step"]
                f=p["face"]
                o=entry["faces"][f-1]=optics(x,self.tmp,p,d["ticks"][t-125:t])
                if k=="act":
                    exact(o["valid"],entry["A"]["faces"][f-1]["valid"],"ACT visibility")
            if k!="act":
                entry["A"]=dict(faces=entry["faces"],ticks=0)
            samples=[(p["tick"],src["phase"],p["pads"],p["qpos"][-7:-4])
                     for p,src in zip(d["ticks"],d["sources"]["A"],strict=True) if p["tick"]%25==0]
            entry["trajectory"]=g.trajectory([x["x"],x["y"],.019],samples)
        if k.startswith("repeat"):
            # The arm holds one command for an extra 25 ticks, scored in its own time coordinates.
            d=dict(d,ticks=[])
        h=entry["history"]=chain(d,x,self.tmp,summary,entry["A"],entry["C"],entry["correct"] if k=="act" and "decision_source" in d else None)
        if k in ("expert","mm","deg"):
            seen=h["observed"]
            h["transition_ticks"]=None
            h["pending_ticks"]=None
            valid=sum(bool(f and f["valid"]) for f in entry["faces"])
            ok=bool(status=="SCAN_ENDED" and seen.get("grasp") and
                    not any(s in seen for s in ("limit","collision","detached","dropped")) and
                    all(f and f["position"]<=.01 and f["angle"]<=5 for f in entry["faces"]))
            entry["A"]=dict(**seen,ticks=len(d["ticks"]),A1=ok,valid=valid,success=ok and valid==2)
            if not ok:
                entry["reasons"].append("F01" if not any(s["phase"]=="grasp" for s in d["sources"]["A"]) else
                                        "F02" if "grasp" not in seen else "F03")
            if any(f and f["rate"]<.8 for f in entry["faces"]):
                entry["reasons"].append("F04")
            if valid<2:
                entry["reasons"].append("F05")
        if status in ("TIMEOUT","INTERRUPTED","SYSTEM_ERROR") and "F10" not in entry["reasons"]:
            entry["reasons"].append("F10")
        entry["driven_ticks"]=dict(A=len(d["ticks"])-entry.get("prefix_ticks",0),
                                    C=len(d["sort"]),repeat=summary["ticks"] if k.startswith("repeat") else 0)
        self.measured=entry

    def accept(self,value):
        out=dict(**value,**(self.measured if value["attempt"] else {}))
        self.results.append(out)
