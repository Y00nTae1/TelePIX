"""Frozen sample units, denominators and stratified uncertainty."""
from collections import Counter,defaultdict
from math import sqrt
import numpy as np

from sim.g7_store import require,exact
from sim.g5_eval import wilson


def rate(n,d):
    require(type(n) is int and type(d) is int and 0<=n<=d,"rate")
    return dict(n=n,d=d,value=n/d if d else None,wilson95=wilson(n,d))


def build(plan,measurements,train):
    reg=plan["design"]
    exact([v["task"] for v in measurements],reg["units"],"unit order")
    table={(v["task"]["index"],v["task"]["key"]):v for v in measurements}
    require(len(table)==len(measurements),"unique units")
    rows=[]
    for r in reg["rows"]:
        i,c,key=r["index"],r["condition"],r["source"]
        if c=="A-1":
            origin=train[i]
            a=origin["score"]
            v=dict(input=origin["input"],summary=dict(origin["end"],ticks=a["ticks"]),
                   attempt=origin["end"]["attempt"],episode=origin["end"]["episode"],
                   faces=a["faces"],reasons=a["reasons"],A=a)
            motion=v
        else:
            v=table[i,key]
            base=r.get("base","expert" if c=="AB-1" or c.startswith("B-") else key)
            motion=table[i,base]
        x=v.get("input",reg["samples"][i] if c!="A-1" else None)
        a=motion.get("A") or {}
        faces=motion.get("faces",[None,None])
        full=all(f is not None for f in faces)
        valid=sum(bool(f and f["valid"]) for f in faces)
        quality=("low","medium","high")[valid] if full else "unobserved"
        decision=v.get("decision")
        defect=bool(x["variant"])
        correct=v.get("correct")
        sent=v.get("goal")
        sort=v.get("C")
        summary=v["summary"]
        status=summary["status"]
        cstarted=bool(sort)
        started=bool(v["attempt"])
        ticks=summary["ticks"]
        done=status not in ("NOT_RUN","SYSTEM_ERROR","INTERRUPTED")
        reasons=list(motion.get("reasons",[]))
        info=True
        if c in ("B-1","B-3a","B-2","B-3b"):
            slot=1 if c in ("B-1","B-3a") else 2
            info=not defect or x["variant"]==slot
            if c.startswith("B-3"):
                repeat=table[i,"repeat"+str(slot)]
                faces=[faces[slot-1],repeat.get("faces",[None,None])[slot-1]]
            else:
                faces=[faces[0],None] if slot==1 else [None,faces[1]]
            full=all(f is not None for f in faces)
            quality="single" if decision else "unobserved"
            valid=sum(bool(f and f["valid"]) for f in faces)
        if correct is False:
            reasons.append("F06" if quality=="high" and info else "F07")
        if c=="C-3":
            started=cstarted
            ticks=(v.get("progress") or {}).get("stages",{}).get("C",{}).get("ticks",0)
        if c=="EXP4-3":
            started=bool(motion["attempt"])
            ticks=motion["summary"]["ticks"]
            done=done and motion["summary"]["status"]=="SCAN_ENDED"
        if c in ("AB-2","AB-1") or c.startswith("B-"):
            started=bool(v.get("request"))
            ticks=0
        if c.startswith("C-"):
            outcome=bool(sort and sort["success"])
        elif c.startswith("A-"):
            outcome=bool(a.get("A1"))
        else:
            outcome=bool(correct)
        history=motion.get("history",{})
        first=[e["phase"]+"/"+e["kind"] if e["kind"] in ("TIMEOUT","LOST") else e["kind"] for e in history.get("first",[])]
        if not first and not outcome:
            first=reasons[:1] or [status if started else "NOT_RUN"]
        face2=faces[1] or {}
        if c in ("C-1","C-2"):
            source=table[i,v["task"]["base"]]
            face2=source.get("faces",[None,None])[1] or {}
        source_ids=[motion["attempt"],v["attempt"]]
        if c in ("C-1","C-2"):
            source_ids.append(source["attempt"])
        if c.startswith("B-3"):
            source_ids.append(repeat["attempt"])
        rows.append(dict(**r,seed=x["seed"],variant=x["variant"],x=x["x"],y=x["y"],yaw=x["yaw"],
            attempt=v["attempt"],episode=v.get("episode"),sources=list(dict.fromkeys(source_ids)),
            first=first,reasons=list(dict.fromkeys(reasons)),terminal=status,missing=summary.get("missing",[]),
            started=started,source_ticks=ticks,driven=bool(ticks),completed=started and done,interrupted=status=="INTERRUPTED",
            system_error=status=="SYSTEM_ERROR",grasp=bool(a.get("grasp")),A1=bool(a.get("A1")),
            A1_valid=bool(a.get("success")),coverage=None if c in ("B-1","B-2","B-3a","B-3b","C-1","C-2") else valid/2,
            two_faces=full and c not in ("B-3a","B-3b"),valid_two=valid==2 and full and quality=="high",quality=quality,information=info,
            input_faces=[f and f.get("id") for f in faces],input_valid=[f and f["valid"] for f in faces],
            motion_status=motion["summary"]["status"],position_m=face2.get("pose"),support=face2.get("support"),
            second_yaw=face2.get("yaw"),angle=face2.get("angle"),position_mm=face2.get("position_mm"),
            visibility=face2.get("rate"),decision=decision,correct=correct,defect=defect,
            detected=bool(decision and decision["defect"] and defect),command=sent,C_started=cstarted,
            placed=bool(sort and sort["success"]),stable_label=bool((v.get("label_bin") or {}).get("success")),
            final=v.get("final",False),e2e=v.get("e2e",False),success=outcome,
            first_action=v.get("first_action"),trajectory=motion.get("trajectory")))
    return rows


def stats(rows):
    d=len(rows)
    def count(k):
        return sum(bool(r[k]) for r in rows)
    def yes(k):
        return rate(count(k),d)
    decisions=[r for r in rows if r["decision"]]
    tp=sum(r["defect"] and r["correct"] for r in decisions)
    tn=sum(not r["defect"] and r["correct"] for r in decisions)
    fp=sum(not r["defect"] and not r["correct"] for r in decisions)
    fn=sum(r["defect"] and not r["correct"] for r in decisions)
    missed=count("defect")-tp-fn
    return dict(planned=d,started=count("started"),not_started=d-count("started"),driven=count("driven"),
                completed=count("completed"),source_ticks=sum(r["source_ticks"] for r in rows),
                interrupted=count("interrupted"),system_error=count("system_error"),retries=0,excluded=0,
                success=yes("success"),failure=d-count("success"),grasp=yes("grasp"),A1=yes("A1"),
                strict_A=yes("A1_valid"),captured=yes("two_faces"),valid=yes("valid_two"),
                decided=yes("decision"),TP=tp,TN=tn,FP=fp,FN=fn,undecided_defects=missed,
                accuracy=rate(tp+tn,len(decisions)),recall=rate(tp,tp+fn),FNR=rate(fn,tp+fn),FPR=rate(fp,tn+fp),
                detection=rate(tp,count("defect")),sort_started=yes("C_started"),
                placement=yes("placed"),conditional=rate(count("placed"),count("C_started")),
                final=yes("final"),e2e=yes("e2e"),information_absent=d-count("information"),
                first=dict(Counter("+".join(r["first"]) for r in rows if r["first"])),
                failures=dict(Counter(k for r in rows for k in r["reasons"])),
                terminal=dict(Counter(r["terminal"] for r in rows)))


def bootstrap(left,right,field,paired=True,high=False):
    """Condition minus reference. No resampling of individual views."""
    def value(r):
        if high and r["quality"]!="high":
            return None
        if field in ("recall","FPR"):
            if r["defect"]!=(field=="recall") or r["decision"] is None:
                return None
            return int(r["decision"]["defect"])
        return r[field]
    def eligible(rows):
        ids={(r["variant"],r["index"]):value(r) for r in rows}
        require(len(ids)==len(rows),"one observation per part")
        return {k:float(v) for k,v in sorted(ids.items()) if v is not None}
    a,b=eligible(left),eligible(right)
    if paired:
        cohort=sorted(set(a)&set(b))
        a,b=({k:z[k] for k in cohort} for z in (a,b))
    data=dict(metric=field,paired=paired,high=high,n=[len(a),len(b)],dropped=[len(left)-len(a),len(right)-len(b)],
              by_type=[[sum(k[0]==i for k in z) for i in range(3)] for z in (a,b)],
              delta=None,percentile95=None,undefined=10000,degenerate=None)
    if not a or not b:
        return data
    rng=np.random.Generator(np.random.PCG64(880008))
    def draws(z):
        total=np.zeros(10000)
        for v in range(3):
            values=np.asarray([x for k,x in z.items() if k[0]==v])
            if len(values):
                total+=values[rng.integers(len(values),size=(10000,len(values)))].sum(axis=1)
        return total/len(z)
    diffs=draws({k:a[k]-b[k] for k in a}) if paired else draws(a)-draws(b)
    lo,hi=np.percentile(diffs,[2.5,97.5],method="linear")
    return dict(data,delta=sum(a.values())/len(a)-sum(b.values())/len(b),
                percentile95=[float(lo),float(hi)],undefined=0,degenerate=bool(lo==hi))


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        c=r["condition"]
        groups[c].append(r)
        groups[c+"/type"+str(r["variant"])].append(r)
        if c=="EXP4-3":
            groups["yaw"+str(r["deg"])].append(r)
        if c.startswith("C-") and c!="C-3":
            groups[f"{c}/goal{r['goal']}"].append(r)
            groups[f"mm{r['mm']}/goal{r['goal']}"].append(r)
        if c in ("AB-1","AB-2"):
            groups[c+"/"+r["quality"]].append(r)
        if c.startswith("B-"):
            groups[c+("/information" if r["information"] else "/absent")].append(r)
    for c in ("AB-1","AB-2"):
        for q in ("high","medium","low","unobserved"):
            groups.setdefault(c+"/"+q,[])
    # Never pool repeated conditions as independent subjects for confidence bounds.
    result={c:stats(v) for c,v in groups.items() if c.split("/")[0] not in ("C-1","C-2","EXP4-3") or "/goal" in c and c.startswith("C-1")}
    repeated={k:dict(planned=len(v),parts=len({r["index"] for r in v}),
                    started=sum(r["started"] for r in v),driven=sum(r["driven"] for r in v),
                    measured=sum(r["C_started"] if k.startswith("C-") else bool(r["decision"]) for r in v),
                    successes=sum(r["success"] for r in v),interrupted=sum(r["interrupted"] for r in v))
              for k,v in groups.items() if k not in result}
    diff={}
    def contrast(a,b,keys,paired=True,high=False):
        out={f:bootstrap(groups[a],groups[b],f,paired,high) for f in keys}
        diff[f"{a} minus {b}"+(" high" if high else "")]=out
        return out
    h1=contrast("A-2","A-1",["A1","A1_valid"],False)["A1"]["delta"]
    contrast("A-2","A-0",["grasp","A1","A1_valid","coverage"])
    h2={}
    for c in ("B-3a","B-3b"):
        m=contrast("B-4",c,["recall","FPR"])
        increase=m["recall"]["delta"]
        fp=m["FPR"]["delta"]
        h2[c]=None if increase is None or fp is None else increase>0 and fp<=.05
    contrast("AB-2","AB-1",["recall","FPR","coverage"])
    signs={}
    for angle in (-2,-5,2,5,-10,10):
        key=f"yaw{angle}"
        contrast(key,"yaw0",["second_yaw","angle","position_mm","visibility","coverage","recall","FPR"])
        m=contrast(key,"yaw0",["recall"],high=True)["recall"]
        signs[key]=dict(stress=abs(angle)>5,high_recall_drop=None if m["delta"] is None else -m["delta"],
                        within_5pp=None if m["delta"] is None else m["delta"]>=-.05)
    goals={f"mm{mm}/goal{n}":result[f"mm{mm}/goal{n}"]["placement"]["value"]>=.9 for mm in (0,-5,5) for n in (0,1)}
    pairs=[]
    for mm in (0,-5,5):
        a=groups[f"mm{mm}/goal0"]
        b=groups[f"mm{mm}/goal1"]
        for left,right in zip(a,b,strict=True):
            exact(left["index"],right["index"],"paired index")
            first=[v["first_action"] for v in (left,right)]
            pairs.append(dict(mm=mm,index=left["index"],attempts=[left["attempt"],right["attempt"]],
                comparable=all(first),delta_1_minus_0=np.subtract(first[1]["target"],first[0]["target"]) if all(first) else None))
    return dict(by_condition=result,repeated=repeated,pairs=pairs,differences=diff,H1=result["A-2"]["A1"]["value"]>=.8 and h1>=-.1,
                H2=h2,H3_2=signs,natural_H3=None,C=goals,counts=dict(Counter(r["condition"] for r in rows)))
