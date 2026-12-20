"""Offline reproduction. Requires only the standard library for verify."""
import sys,json,hashlib,math,argparse,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def require(ok,message):
    if not ok:raise ValueError(message)
def encode(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,default=lambda a:a.tolist())
def exact(a,b,why):
    require(encode(a)==encode(b),why)
def read(name):
    return json.loads((ROOT/name).read_bytes())
def verify():
    manifest=read('inventory.json')
    actual={}
    for p in ROOT.rglob('*'):
        require(p.resolve()==p and p.resolve().is_relative_to(ROOT),'link')
        if p.is_file() and p!=ROOT/'inventory.json':
            with p.open('rb') as f:
                actual[p.relative_to(ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(f,'sha256').hexdigest())
    exact(actual,manifest,'inventory mismatch')
    for url in re.findall(r'href="([^"]+)"',(ROOT/'index.html').read_text('utf8')):
        require(url in manifest,'broken or external link '+url)
    print('verified',len(actual))
def chart(rows):
    dots=[]
    for r in rows:
        if r['condition']=='A-2':
            x,y=400+2200*(r['x']-.58),310-2200*r['y']
            color={'collision':'#ce432c','settle/TIMEOUT':'#197681','approach/TIMEOUT':'#9769ce'}[r['first'][0]]
            dots.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{color}"><title>{r["index"]}</title></circle>')
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 620"><path d="M0 310H800 M400 0V620" stroke="#afc6cd"/>'+''.join(dots)+'</svg>'
def timeline():
    for name,count in [('expert',540),('failure',159)]:
        x=read('data/'+name+'.json')
        exact(len(x['frames']),count,'frame count')
        cursor=0
        for r in x['frames']:
            exact(r['start'],cursor,'video clock')
            cursor+=r['count']
            require(abs(r['time']-r['step']*.002)<1e-7,'sim time')
            exact(r['frame'],r['episode']+'_'+str(r['step']).zfill(5 if name=='expert' else 1),'frame binding')
            if r['action']:
                exact(r['action'],r['episode']+'_'+str(r['step']//25 if name=='expert' else r['step']),'action binding')
        exact(cursor,int(x['stream']['nb_frames']),'decoded count')
    rows=read('data/table.json')
    for frame in x['frames']:
        i=int(frame['case'].split()[-1])
        row=rows[i]
        if i in (0,460):
            exact(frame['attempt'],row['attempt'],'attempt')
            if frame['step']+25==frame['terminal']['tick']:
                exact(frame['terminal']['tick'],{0:1000,460:12725}[i],'end tick')
        else:
            require(frame['capture'] in row['input_faces'],'B source')
    units=read('data/units.json')
    for i,attempt in read('data/parents.json').items():
        require(rows[int(i)]['input_faces'][0] in next(u['faces'] for u in units if u['attempt']==attempt),'shared view')
def results(out):
    rows=read('data/table.json')
    units=read('data/units.json')
    exact([len(rows),len(units),sum(u['ticks'] for u in units)],[1268,1140,1828075],'population')
    require(len({u['attempt'] for u in units})==1140,'attempt identity')
    summary=summarize(rows)
    exact(summary,read('data/statistics.json'),'statistics')
    c=[u['physical']['C'] for u in units if 'C' in u.get('physical',{})]
    exact([len(c),sum(x['occupied'] for x in c),sum(bool(x['drop']) for x in c),sum(bool(x['collision']) for x in c)],[72,14,41,69],'C')
    print('ACT',summary['by_condition']['A-2']['e2e'],'C',len(c),'groups',len(summary['by_condition']))
    tmp=out.with_name(out.name+'.partial')
    require(not out.exists(),'output exists')
    tmp.mkdir(parents=True)
    (tmp/'statistics.json').write_text(encode(summary),encoding='utf8')
    (tmp/'positions.svg').write_text(chart(rows),encoding='utf8')
    tmp.rename(out)
from collections import Counter,defaultdict
from math import sqrt
def wilson(n,d):
    if not d:
        return None
    z=1.959963984540054
    c=(n+.5*z*z)/(d+z*z)
    r=z*math.sqrt(n*(d-n)/d+.25*z*z)/(d+z*z)
    return [max(0,c-r),min(1,c+r)]


def rate(n,d):
    require(type(n) is int and type(d) is int and 0<=n<=d,"rate")
    return dict(n=n,d=d,value=n/d if d else None,wilson95=wilson(n,d))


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

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['verify','results'])
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    verify()
    timeline()
    if a.task=='results':
        import numpy as np
        require(np.__version__=='1.26.4','numpy==1.26.4 required')
        require(a.out is not None and not a.out.resolve().is_relative_to(ROOT),'use external --out')
        results(a.out)



