"""Evaluation is a separate, post-publication pass, never an input to control."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from sim.g3_raw import require
from sim.g5_eval import measure,rows
from sim.g6_eval import placement
from sim.g7_inputs import W,SHAS,saved
from sim.g7_session import History,registration
from sim.g7_store import Journal,canonical,sha,owner
from sim.g6_io import atomic


def progress():
    return dict(stages={s:dict(load=0,ready=0,request=0,response=0,action=0,ticks=0,
                               first_tick=None,last_tick=None) for s in "ABC"},
                captures=[],response=None,decision=None,goal=None,C_end=None)


class Projection:
    """Lossless projection for the previously approved G5 evaluator."""
    def __init__(self,tmp):
        self.tmp=tmp
        self.by_id={}

    def __call__(self,row,blobs):
        key=row["attempt"]
        data=self.by_id.setdefault(key,dict(cycles=[],chunks=[],caps=[],ticks=[],sort=[],delta=None))
        v=row["value"]
        k=row["kind"]
        meta=v["meta"]
        obj=v["data"]
        log=data.setdefault("progress",progress())
        stage=v["stage"]
        if stage:
            counter=log["stages"][stage]
            if k in ("load","ready","action"):
                counter[k]+=1
            if k in ("request","B_request"):
                counter["request"]+=1
            if k in ("chunk","B_result"):
                counter["response"]+=1
            if k=="physics" and obj["ticks"]:
                counter["ticks"]+=len(obj["ticks"])
                counter["first_tick"]=counter["first_tick"] or obj["ticks"][0]["tick"]
                counter["last_tick"]=obj["ticks"][-1]["tick"]
        if k=="capture":
            log["captures"].append(meta)
        if k=="B_result":
            log["response"]=obj["result"]
        if k in ("decision","goal"):
            log[k]=meta
        if k=="end" and stage=="C":
            log["C_end"]=meta["status"]
        if k=="pixel_delta":
            data["delta"]=meta
        if k=="handoff":
            data["origin"]=obj
        if v["stage"]=="C" and k=="physics":
            data["sort"].extend(obj["ticks"])
        if v["stage"]!="A":
            return
        if k=="ready":
            data["handshake"]=obj["handshake"]
            data["start"]=row["wall"]
        if k in ("observe","capture"):
            folder=self.tmp/key
            folder.mkdir(exist_ok=True)
            fid=meta["frame_id"]
            images={}
            for name,raw in zip(("work","inspect"),blobs):
                p=folder/(fid+"_"+name+".png")
                if p.exists():
                    require(p.read_bytes()==raw,"reused capture frame mismatch")
                else:
                    p.write_bytes(raw)
                images[name]=dict(path=p.name,sha256=sha(raw))
            if k=="observe":
                data["cycles"].append(dict(step=v["step"],phase=v["phase"],q=meta["q"][:6],gap=meta["q"][6],
                    ctrl=meta["ctrl"],frame_id=fid,images=images,capture_id=None,applied=0,reason="OUT_OF_RANGE"))
            else:
                data["caps"].append(dict(**meta,images=images))
                data["cycles"][-1]["capture_id"]=meta["capture_id"]
        elif k=="action":
            data["cycles"][-1].update(**meta,chunk=meta["seq"])
        elif k=="chunk":
            data["chunks"].append(dict(**obj,chunk=obj["request"]["seq"],frame_id=data["cycles"][-1]["frame_id"]))
        elif k=="physics":
            data["ticks"].extend(obj["ticks"])
        elif k=="transition":
            data["cycles"][-1].update(**meta,applied=25)
            data["stop"]=row["wall"]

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
        return result,compare(d,folder,x["index"],status)


def compare(d,folder,index,status):
    old=W/"rollout"/f"attempt_{12+index:02d}"
    cycles=list(rows(old/"cycles.jsonl"))
    chunks=iter(rows(old/"chunks.jsonl"))
    ticks=iter(rows(old/"physics.jsonl"))
    current=iter(d["chunks"])
    for i,(a,b) in enumerate(zip(cycles,d["cycles"])):
        for k in ("step","phase","work","inspect","q","gap","ctrl","reset","prediction","actions","offset","target",
                  "physics","event","discarded"):
            diff=dict(step=i*25,field=k)
            if k in ("work","inspect"):
                if a["images"][k]["sha256"]!=b["images"][k]["sha256"]:
                    lhs=np.asarray(Image.open(old/a["images"][k]["path"]),dtype=int)
                    rhs=np.asarray(Image.open(folder/b["images"][k]["path"]),dtype=int)
                    return dict(**diff,channels=int(np.count_nonzero(lhs-rhs)),maximum=int(abs(lhs-rhs).max()))
                continue
            if k in ("reset","prediction","actions"):
                if a["offset"] or b["offset"]:
                    continue
                if k=="reset":
                    u,v=next(chunks),next(current)
                    left,right=u["request"][k],v["request"][k]
                else:
                    left,right=u[k],v[k]
            elif k=="physics":
                for t in d["ticks"][i*25:(i+1)*25]:
                    prev=next(ticks)
                    for field in t.keys()-{"action_id"}:
                        if prev[field]!=t[field]:
                            return dict(**diff,tick=t["tick"],component=field,old=prev[field],new=t[field])
                continue
            else:
                left,right=a.get(k),b.get(k)
            if left!=right:
                return dict(**diff,old=left,new=right)
    end=json.loads((old/"end.json").read_bytes())
    if len(cycles)!=len(d["cycles"]) or end["status"]!=status:
        return dict(field="end",old=[len(cycles),end["status"]],new=[len(d["cycles"]),status])
    return None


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
        entry["unrecorded_possible"]=s["status"]=="INTERRUPTED"
        complete=s["status"] not in ("INTERRUPTED","SYSTEM_ERROR")
        x=h.plan["schedule"][case]
        if "pair" in x:
            if log["decision"] is not None:
                x,_=saved(x["pair"])
        elif d.get("cycles"):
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
        attempts.append(entry)
    first={}
    for entry in attempts:
        first.setdefault(entry["case"],entry)
    dev=[c for c in planned if c.startswith("DEV")]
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


def metrics(root):
    j=Journal(root,readonly=True)
    try:
        plan=json.loads(j.db.execute("SELECT raw FROM events WHERE id=1").fetchone()[0])["value"]
        h=History(root,registration(plan["run"],plan["mode"]))
        with TemporaryDirectory(dir=root.parent) as tmp:
            projection=Projection(Path(tmp))
            h.validate(j,observer=projection)
            return dict(**evaluate(h,projection),head=j.head)
    finally:
        j.close()


def publish(root):
    with owner():
        result=metrics(root)
        require(result["closed"] and not result["historical"],"require closed current run")
        atomic(root/"metrics.json",result)
        return result
