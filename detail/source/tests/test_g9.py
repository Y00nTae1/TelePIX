"""TEST_ONLY. Anonymous aggregation, real DEV_REHEARSAL fragments, no reservation access."""
import copy
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sim.g7_store import Journal,canonical,exact,uid,sha
from sim.g7_inputs import read
from sim.g5_rollout import Transition,PHASES

SIM=importlib.util.find_spec("mujoco") is not None
if SIM:
    from sim.g9_inputs import put
    from sim.g9_session import design,History,Reader
    from sim.g9_tables import bootstrap,rate,build,summarize
    from sim.g9_measure import Observer,chain
    from sim.g9_report import receipt
    from sim.g9_trials import Trial
    from sim.g9_registration import decode
    from sim import g8_metrics as g


class Input(unittest.TestCase):
    def test_lost(self):
        for gap in (.03499999,.035,.045,.04500001):
            f=Transition()
            f.index=3
            f.phase=PHASES[3]
            for n in range(1,6):
                e=f.advance(.1,.1,gap)
                self.assertEqual(e["lost"],n if gap<.035 or gap>.045 else 0)
                self.assertEqual(e["next_phase"]=="LOST",n==5 and (gap<.035 or gap>.045))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"ML")
    def test_masks(self):
        from sim.g4_data import tensors
        from sim.g7_inputs import saved
        for i in (0,1):
            _,captures=saved(i)
            pair=np.stack([c[2][1] for c in captures])
            for m in ("00","10","01","11"):
                px,keep=tensors([(pair,[True,True])],m,"cpu")
                self.assertEqual(keep.tolist(),[[c=="1" for c in m]])
                self.assertTrue(np.array_equal(px[0].permute(0,2,3,1).numpy(),pair))


@unittest.skipUnless(SIM,"sim")
class Controls(unittest.TestCase):
    def test_design(self):
        # No locations, goals or generator. Anonymous labels for count testing only.
        samples=[dict(index=i,variant=v) for i,v in enumerate([0,1,0,2]*25)]
        a=[dict(input=dict(index=i)) for i in range(12)]
        p=design(samples,a,False)
        self.assertEqual(len(p["rows"]),1268)
        self.assertEqual(len(p["S"]),12)
        self.assertEqual(len(p["units"]),100+800+12*20)
        self.assertEqual(sum(t["kind"]=="sort" for t in p["units"]),72)
        self.assertRaises(ValueError,design,samples[:-1],a,False)
        self.assertRaises(ValueError,decode,b"TEST_ONLY corrupted",dict(reservation_metadata_only=""))
        for x in (float("nan"),float("inf")):
            self.assertRaises(ValueError,canonical,[x])
        for x in (None,True,1.,[1]):
            self.assertRaises(ValueError,exact,x,1,"typed")

    def test_interval(self):
        self.assertIsNone(rate(0,0)["value"])
        self.assertIsNone(rate(0,0)["wilson95"])
        r=[dict(variant=i%2,index=i,A1=i%2) for i in range(8)]
        d=bootstrap(r,r,"A1")
        self.assertEqual(d["percentile95"],[0.,0.])
        self.assertTrue(d["degenerate"])
        self.assertEqual(bootstrap(r,[],"A1")["undefined"],10000)
        self.assertRaises(ValueError,bootstrap,r+r,r,"A1")
        self.assertEqual(bootstrap(r,r[:4],"A1")["dropped"],[4,0])
        self.assertEqual(bootstrap(r,r[:4],"A1",False)["n"],[8,4])

    def test_partial(self):
        root=Path("artifacts/G8/i03")
        x=read(root/"registration.json")["schedule"]["VAL23"]
        key=read(root/"attempts.json")["attempts"][23]["attempt"]
        j=Journal(root/"stream",readonly=True)
        self.addCleanup(j.close)
        with tempfile.TemporaryDirectory() as tmp:
            pr=g.ValProjection(Path(tmp))
            for raw,w,v in j.db.execute("SELECT raw,work,inspect FROM events ORDER BY id"):
                import json
                row=json.loads(raw)
                if row["attempt"]==key and row["kind"]!="begin":
                    pr(row,[w,v])
                    if row["kind"]=="transition" and row["value"]["step"]==1550:
                        break
            d=pr.by_id[key]
            for n in (0,1,24,25,1535,1536,1550):
                hist=chain(dict(d,ticks=d["ticks"][:n]),x,tmp,dict(status="INTERRUPTED",ticks=n),None,None,None)
                self.assertEqual(hist["pending_ticks"],n)
                self.assertEqual(hist["first"][0]["kind"],"collision" if n>=1536 else "INTERRUPTED")
            obs=Observer(Path(tmp))
            obs.start(dict(input=x,task=dict(kind="act")))
            for n in (4,5):
                obs(dict(kind="transition",attempt="TEST_ONLY",id=n,images=None,value=dict(stage=None,phase="transport",
                    time=n*.05,step=n*25,data=None,meta=dict(event=dict(next_phase="LOST" if n==5 else "transport",lost=n)))),(None,None))
                self.assertEqual(bool(obs.d["failures"]),n==5)
            late=dict(d,ticks=d["ticks"][:1550],failures=obs.d["failures"])
            late["failures"][0][0].update(row=999999,tick=1550)
            for status in ("LOST","INTERRUPTED"):
                hist=chain(late,x,tmp,dict(status=status,ticks=1550),None,None,None)
                self.assertEqual(hist["first"][0]["kind"],"collision")
                self.assertEqual(hist["events"][1]["kind"],"LOST")


@unittest.skipUnless(SIM and os.getenv("G9_DEV"),"rehearsal source in sim")
class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(os.environ["G9_DEV"])
        assert cls.root.name.startswith("DEV_REHEARSAL_")
        cls.plan=read(cls.root/"plan.json")
        cls.j=Journal(cls.root/"stream",readonly=True)

    @classmethod
    def tearDownClass(cls):
        cls.j.close()

    def test_receipt(self):
        self.obs=read(self.root/"analysis/measurements.json")
        receipt(self.root)
        train=read(self.root.parent/"inputs.json")["train"]
        rows=build(self.plan,self.obs,train)
        exact(rows,read(self.root/"analysis/table.json"),"recompute")
        r=read(self.root/"analysis/summary.json")
        for k,v in summarize(rows).items():
            exact(v,r[k],k)
        self.assertRaises(ValueError,build,self.plan,self.obs[1:],train)
        self.assertRaises(ValueError,build,self.plan,self.obs[::-1],train)
        self.assertRaises(ValueError,build,self.plan,self.obs+self.obs[:1],train)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"summary.json"
            put(path,r)
            self.assertRaises(ValueError,put,path,{})

    def test_history(self):
        # Reissue TEST_ONLY prefix copies, replay on each side of the publication write.
        import json
        root=self.root/"stream"
        head=list(self.j.db.execute("SELECT * FROM events ORDER BY id LIMIT 12"))
        for n in (1,2,3,4,5,7,8,9,10,11,12):
            with self.subTest(n=n),tempfile.TemporaryDirectory() as tmp:
                j=Journal(Path(tmp)/"TEST_ONLY",create=True)
                try:
                    with j.db:
                        j.db.executemany("INSERT INTO events VALUES(?,?,?,?,?)",head[:n])
                    for turn in range(3):
                        j.seq,j.head,j.wall=0,"",0.
                        h=History(root,self.plan)
                        if n>=3 and turn==0:
                            with patch.object(j,"append",side_effect=KeyboardInterrupt):
                                self.assertRaises(KeyboardInterrupt,h.validate,j,True)
                        else:
                            h.validate(j,True)
                            self.assertEqual(len(h.finished),int(n>=3))
                            if h.finished:
                                self.assertEqual(h.finished[0]["summary"]["status"],"INTERRUPTED")
                                self.assertEqual(h.next()["kind"],"expert")
                finally:
                    j.close()

    def test_errors(self):
        import json
        for name in ("missing","model","worker"):
            with tempfile.TemporaryDirectory() as tmp:
                j=Journal(Path(tmp)/"TEST_ONLY",True)
                try:
                    begin=json.loads(self.j.db.execute("SELECT raw FROM events WHERE id=3").fetchone()[0])["value"]
                    if name=="missing":
                        begin["python"]=str(Path(tmp)/"없는 파일.exe")
                    with patch("sim.g7_run.pin",side_effect=RuntimeError("model") if name=="model" else None),patch(
                            "sim.g7_run.Client",side_effect=OSError("worker")):
                        result=Trial(j,begin,Path(tmp),{},cache={}).execute()
                    self.assertEqual(result["status"],"SYSTEM_ERROR")
                    j.seq,j.wall,j.head=0,0.,""
                    rd=Reader(j)
                    exact(Trial(j,begin,Path(tmp),{},rd,cache={}).execute(),result,"error replay")
                    self.assertIsNone(rd.peek())
                finally:
                    j.close()

    def test_branches(self):
        """Isolated readback. The copied images and SQLite chain are regenerated on mutation."""
        import json
        from sim.g9_trials import factory
        from sim.g7_inputs import rgb
        from sim.g7_run import EndPrefix
        root=self.root/"stream"
        captures={}
        parts={}
        for raw,w,b in self.j.db.execute("SELECT raw,work,inspect FROM events ORDER BY id"):
            r=json.loads(raw)
            k,v=r["kind"],r["value"]
            if k=="begin":
                task=v["task"]
                name=task["key"]
                parts[name]=[v,[]]
            elif k=="closed":
                break
            elif k not in ("registration","session","commit","missing","interrupted"):
                if name in ("expert","repeat1","both","expertG0","single2","double1","mm-5","deg-2"):
                    if name!="expertG0" or len(parts[name][1])<14:
                        parts[name][1].append([k,v,(w,b) if w else None])
                if name=="expert" and k=="capture":
                    m=v["meta"]
                    captures["face"+str(m["face"])]=dict(id=m["capture_id"],pair=[rgb(w),rgb(b)],
                                                       snapshot=m["snapshot"],hold=m["hold"])
                if k=="branch" and name=="expert":
                    m=v["meta"]
                    captures[m["tag"]]=dict(id=parts[name][0]["episode"]+"_"+m["tag"],snapshot=m["snapshot"],arm=m["arm"])
        captures["end:expert"]=captures["face2"]
        def test(name,stop=None,attack=None):
            begin,records=parts[name]
            key=begin["attempt"]
            clients={}
            with tempfile.TemporaryDirectory() as tmp:
                out=Journal(Path(tmp)/"TEST_ONLY",True)
                try:
                    for idx,(k,v,pair) in enumerate(records[:stop]):
                        images=[rgb(p) for p in pair] if pair else None
                        v=copy.deepcopy(v)
                        if k=="ready" and not v["data"]["created"]:
                            clients["inspect"]={n:v["data"][n] for n in ("count","pid","nonce")}
                        if attack=="swap" and k=="capture":
                            images.reverse()
                        if attack=="pixel" and k=="capture":
                            images[0]=images[0].copy()
                            images[0][0,0,0]^=1
                        if attack=="mask" and k=="B_request":
                            v["meta"]["mask"].reverse()
                        if attack=="goal" and k=="handoff":
                            v["meta"]["goal"]=1
                        if attack=="face" and k=="capture":
                            v["meta"]["face"]=2
                        if attack=="time" and k=="physics":
                            v["data"]["ticks"][0]["time"]+=.002
                        if attack=="missing" and k=="action":
                            continue
                        if attack=="cross" and k=="action":
                            key=uid()
                        out.append(key,k,v,images)
                        if attack=="duplicate" and k=="action":
                            out.append(key,k,v)
                    out.seq,out.wall,out.head=0,0.,""
                    reader=Reader(out)
                    trial=factory(begin)(out,begin,root,clients,reader,cache=captures)
                    trial.unique=lambda n: self.assertEqual(len(n),32)
                    result=trial.execute()
                    self.assertIsNone(reader.peek())
                    return result
                finally:
                    if "reader" in locals():
                        reader.events.close()
                    out.close()
        for name in ("repeat1","both","single2","mm-5","deg-2"):
            self.assertNotEqual(test(name)["status"],"SYSTEM_ERROR")
        for name in ("repeat1","both","expertG0","mm-5","deg-2"):
            records=parts[name][1]
            cuts={0,len(records)-1}
            for n,(kind,v,_) in enumerate(records):
                if kind in ("origin","capture","B_request","B_result","decision","handoff","ready","observe","end"):
                    cuts.update([n,n+1])
            for stop in sorted(cuts):
                if stop<len(records):
                    self.assertRaises(EndPrefix,test,name,stop)
            print("TEST_ONLY prefix",name,sorted(cuts))
        for attack in ("swap","pixel","face","time","cross","duplicate","missing","mask","goal"):
            name={"mask":"single2","goal":"expertG0"}.get(attack,"repeat1")
            with self.subTest(attack=attack):
                self.assertRaises(ValueError,test,name,None,attack)
                print("TEST_ONLY rejected",attack)

    def test_final_publication(self):
        import json
        root=self.root/"stream"
        rows=[]
        for row in self.j.db.execute("SELECT * FROM events ORDER BY id"):
            rows.append(row)
            if json.loads(row[1])["kind"]=="commit":
                break
        for n in (-2,-1,0):
            with tempfile.TemporaryDirectory() as tmp:
                j=Journal(Path(tmp)/"TEST_ONLY",True)
                try:
                    with j.db:
                        j.db.executemany("INSERT INTO events VALUES(?,?,?,?,?)",rows[:len(rows)+n])
                    for turn in range(2):
                        j.seq,j.wall,j.head=0,0.,""
                        h=History(root,self.plan)
                        h.validate(j,True)
                        self.assertEqual(len(h.finished),1)
                        self.assertEqual(h.finished[0]["summary"]["status"],"INTERRUPTED" if n==-2 else "TIMEOUT")
                        self.assertEqual(h.finished[0]["summary"]["ticks"],1000)
                        self.assertEqual(h.next()["key"],"expert")
                    j.append(None,"closed",h.totals())
                    j.seq,j.wall,j.head=0,0.,""
                    self.assertRaises(ValueError,History(root,self.plan).validate,j,True)
                finally:
                    j.close()
                print("TEST_ONLY end/marker",n,"no retry, premature close rejected")
