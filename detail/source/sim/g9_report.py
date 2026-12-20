"""Generate tables and source-linked REPLAY from a closed, validated stream."""
from collections import Counter
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from PIL import Image,ImageDraw

from sim.g7_store import Journal,canonical,exact,require,sha,uid
from sim.g9_inputs import read,put,digest,SHAS
from sim.g9_measure import Observer
from sim.g9_registration import plan_for
from sim.g9_session import History
from sim.g9_tables import build,summarize


def inventory(stage):
    return {p.relative_to(stage).as_posix():digest(p) for p in sorted(stage.rglob("*"))
            if p.is_file() and p!=stage/"receipt.json"}


def binding(root):
    names=["plan.json","stream/events.db","armed.json"]
    if root.name=="EVALUATION":
        names+=["registered.bin","exposure.json"]
    return dict(inputs=digest(root.parent/"inputs.json"),**{n:digest(root/n) for n in names})


def receipt(root):
    path=root/"analysis"
    proof=read(path/"receipt.json")
    exact(binding(root),proof["inputs"],"source changed")
    exact(inventory(path),proof["published"],"publication changed")
    require({"measurements.json","table.json","summary.json","cases.json","graph.png","selection.json"}<=set(proof["published"]),"incomplete report")
    return proof


def graph(stage,rows,report,mode):
    im=Image.new("RGB",(1080,780),"white")
    d=ImageDraw.Draw(im)
    def text(x,y,s,size=15):
        d.text((x,y),s,fill="#112b49",font_size=size)
    text(28,14,mode+"   |   REPLAY   |   planned denominators",20)
    text(30,60,"A-2     ACT by object x/y (mm)    green: A1    red: failure")
    d.rectangle((42,100,442,340),outline="#6a788d")
    for r in rows:
        if r["condition"]=="A-2":
            x,y=42+2000*(r["x"]-.45),220-1000*r["y"]
            d.ellipse((x-3,y-3,x+3,y+3),fill="#00856f" if r["A1"] else "#b73d44")
    text(40,346,"450")
    text(426,346,"650")
    text(190,346,"y: -120 to +120")
    text(500,60,"Second face: commanded vs measured yaw (degrees)")
    d.rectangle((528,100,928,340),outline="#6a788d")
    d.line((548,320,908,120),fill="#b7bec8")
    for r in rows:
        if r["condition"]=="EXP4-3" and r["second_yaw"] is not None:
            x,y=728+18*r["deg"],220-10*r["second_yaw"]
            if 100<=y<=340:
                d.ellipse((x-3,y-3,x+3,y+3),fill="#00856f" if r["valid_two"] else "#b73d44")
    text(536,346,"-10")
    text(724,346,"0")
    text(895,346,"+10")
    text(933,346,"green: valid pair")
    text(30,389,"Stage / endpoint")
    text(280,389,"n / d     Wilson 95%")
    text(550,389,"Condition")
    text(680,389,"Recall (TP/defect)")
    text(885,389,"FPR (FP/normal)")
    def val(r):
        return f"{r['n']}/{r['d']}  "+("N/A" if not r["d"] else f"[{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}]")
    table=report["by_condition"]
    for i,(name,v) in enumerate([("ACT "+k,table["A-2"][k]) for k in
            ("grasp","A1","valid","decided","sort_started","e2e","final")]+
            [("Expert A1",table["A-0"]["A1"]),("C-1 goal 0",table["mm0/goal0"]["placement"]),
             ("C-1 goal 1",table["mm0/goal1"]["placement"])]):
        y=424+i*30
        text(30,y,name)
        text(280,y,val(v))
    for i,name in enumerate(("B-1","B-2","B-3a","B-3b","B-4","AB-2","AB-1/high","AB-1/medium","AB-1/low")):
        y=424+i*30
        text(550,y,name)
        text(680,y,val(table[name]["recall"]))
        text(885,y,val(table[name]["FPR"]))
    text(30,745,"Raw units in measurements.json. Counts by condition share participants. Missing views are not negative labels.")
    im.save(stage/"graph.png")


def select(rows):
    first={}
    for i,r in enumerate(rows):
        c=r["condition"]
        if "deg" in r:
            c+=f"_{r['deg']}"
        elif "mm" in r:
            c+=f"_{r['mm']}_{r['goal']}"
        outcome="success" if r["success"] else "failure"
        first.setdefault(c,{})
        first[c].setdefault(outcome,i)
        for reason in r["first"]:
            first[c].setdefault("first "+reason,i)
        for name in ("success","failure"):
            if name in first[c] and rows[first[c][name]]["index"]>r["index"] and name==outcome:
                first[c][name]=i
    for c in first.values():
        for outcome in ("success","failure"):
            c.setdefault(outcome,None)
    return first


def cards(root,stage,j,rows,measured,plan):
    selection=select(rows)
    put(stage/"selection.json",selection)
    index={r["attempt"]:r for r in measured if r["attempt"]}
    captures={f["capture"]:f for r in measured for f in r.get("frames",[]) if f["capture"]}
    out=stage/"replay"
    out.mkdir()
    mapping={}
    for i in sorted({n for c in selection.values() for n in c.values() if n is not None}):
        r=rows[i]
        rec=index.get(r["attempt"],{})
        if r["condition"]=="A-1":
            mapping[str(i)]=dict(archive="artifacts/G5/run/rollout/"+r["attempt"],episode=r["episode"])
            continue
        frames=rec.get("frames",[])
        photo_ids=(rec.get("request") or {}).get("slots",[])
        if photo_ids:
            frames=[captures[a] for a in photo_ids if a]
        if not frames:
            frames=[None]
        chosen=[f for n,f in enumerate(frames) if n==len(frames)-1 or f and f["capture"]]
        mapping[str(i)]=[]
        for ix,f in enumerate(chosen):
            im=Image.new("RGB",(980,420),"#102039")
            d=ImageDraw.Draw(im)
            def draw(x,y,text,size=15):
                d.text((x,y),text,fill="white",font_size=size)
            condition=r["condition"]
            mode=("ACT" if r["source"]=="act" else "ACT-SORT CONTROL" if condition.startswith("C-")
                  else "EXPERT" if r["source"]=="expert" else "B CONTROL / EXPERT INPUT")
            draw(18,10,f"REPLAY   {mode}    {condition}   row {i}   seed {r['seed']}   {r['terminal']}",19)
            draw(18,41,f"{root.name}   run {plan['run']}")
            draw(18,66,f"episode {r['episode']}    attempt {r['attempt']}")
            if f:
                raw,w,b=j.db.execute("SELECT raw,work,inspect FROM events WHERE id=?",(f["id"],)).fetchone()
                source=json.loads(raw)
                exact(source["images"],[sha(w),sha(b)],"camera")
                exact(source["images"],f["images"],"frame")
                require(source["attempt"]==f["attempt"] and source["value"]["meta"]["frame_id"]==f["frame"],"identity")
                for offset,blob in ((18,w),(284,b)):
                    im.paste(Image.open(io.BytesIO(blob)),(offset,101))
                draw(18,366,"WORK                              INSPECT")
                draw(18,392,f"frame {f['frame']}  source attempt {f['attempt']}",14)
                draw(560,106,f"event {f['id']}   {f['phase']}   {f['stage']}")
                draw(560,134,f"frame tick {f['step']}   t={f['time']:.6f} s")
                draw(560,163,"capture "+str(f["capture"]),13)
                draw(560,190,"action "+str(f["action"]),13)
            else:
                draw(18,105,"NO FRAME RECORDED")
            draw(560,222,"end tick "+str((rec.get("end") or {}).get("tick")))
            draw(560,250,"B "+str((r["decision"] or {}).get("score"))+"   C goal "+str(r["command"]))
            draw(560,277,"decision "+str(rec.get("episode") if r["decision"] else None),13)
            draw(560,303,"first "+str(r["first"]))
            draw(560,330,"   ".join(k+" "+v[:9] for k,v in SHAS.items()),13)
            path=out/f"row{i:04d}_{ix}.png"
            im.save(path)
            mapping[str(i)].append(dict(file=path.relative_to(stage).as_posix(),frame=f,models=SHAS,
                                        end=rec.get("end"),decision=r["decision"]))
    put(stage/"cases.json",mapping)


def analyze(root):
    start=time.perf_counter()
    inputs=read(root.parent/"inputs.json")
    plan=read(root/"plan.json")
    exact(plan,plan_for(root,inputs,plan["run"],plan["version"],root.name!="EVALUATION"),"plan")
    dest=root/"analysis"
    if dest.exists():
        print("existing",receipt(root)["inputs"])
        return
    before=binding(root)
    stage=root/("partial_"+uid())
    stage.mkdir()
    j=Journal(root/"stream",readonly=True)
    try:
        with TemporaryDirectory(dir=root) as tmp:
            observer=Observer(Path(tmp))
            h=History(root/"stream",plan,observer)
            h.validate(j)
            require(h.closed,"not finalized")
            measured=observer.results
            rows=build(plan,measured,inputs["train"])
            report=summarize(rows)
            report.update(run=plan["run"],mode=plan["mode"],totals=h.totals(),head=j.head)
            put(stage/"measurements.json",measured)
            put(stage/"table.json",rows)
            put(stage/"summary.json",report)
            graph(stage,rows,report,root.name)
            cards(root,stage,j,rows,measured,plan)
    finally:
        j.close()
    exact(binding(root),before,"raw changed")
    put(stage/"receipt.json",dict(inputs=before,published=inventory(stage)))
    stage.rename(dest)
    print("published",root,len(rows),time.perf_counter()-start,digest(dest/"receipt.json"))
