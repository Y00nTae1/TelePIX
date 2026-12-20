"""TEST_ONLY. Replay bounded prefixes from an existing Val DB; no new physics."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import importlib.util
import numpy as np

ROOT=Path(os.getenv("G8_VAL","artifacts/G8/i01"))
if importlib.util.find_spec("mujoco"):
    from sim import g8_metrics as g
    from sim import g8_validation as v
    from sim.g7_store import uid,Journal,canonical
    from sim.g7_session import History,header


@unittest.skipUnless(importlib.util.find_spec("mujoco"),"sim interpreter")
class Thresholds(unittest.TestCase):
    def test_boundaries(self):
        good=[.01,5,5,.009,.09,10,.8]
        self.assertTrue(g.valid(*good))
        for i,limit in enumerate([.01,5,5,.01,.1,10,.8]):
            for direction in (-1,0,1):
                p=good.copy()
                p[i]=np.nextafter(limit,limit+direction)
                expected=direction>=0 if i>=5 else direction<0 if i>=3 else direction<=0
                self.assertEqual(g.valid(*p),expected)
        with self.assertRaises(ValueError):
            g.valid(float("nan"),*good[1:])
        with self.assertRaises(ValueError):
            g.optics(None,1,[None]*124,None)

    def test_projection(self):
        for shift,n in [(0,4),(-1,2),(300,0)]:
            count,inside,_=g.pixels(np.array([[0,0],[2,0],[2,2],[0,2]])+[shift,0])
            self.assertEqual((count,len(inside)),(4,n))
        self.assertEqual(g.signed(np.eye(3),2),-180)
        self.assertEqual(g.signed(np.diag([-1.,-1.,1]),1),-180)
        self.assertIsNone(g.signed(np.zeros((3,3)),1))
        self.assertFalse(g.valid(0,0,0,0,0,16,.75))
        for n in range(3):
            f=[dict(valid=True,yaw=.4)]*n+[None]*(2-n)
            d=g.distributions([dict(trajectory=dict(all=None,approach=None),coverage=n/2,
                                    faces=f,first_failure=None)])
            self.assertEqual(d["1_valid"]+d["2_valid"],n)
            self.assertEqual(d["coverage"]["p"][2],n/2)

    def test_signs(self):
        for xs in ([None]*50,[1,2,3,4,5]*2,[-1]*5+[1]*5,[-1,-2,-3,-4,-5]+[1,2,3,4,7]):
            self.assertFalse(g.levels(xs)["natural"])
        self.assertTrue(g.levels([-1,-2,-3,-4,-5,1,2,3,4,5])["natural"])


@unittest.skipUnless(importlib.util.find_spec("mujoco") and (ROOT/"stream/events.db").is_file(),"existing Val stream")
class Prefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=v.checked(ROOT)
        j=Journal(ROOT/"stream",readonly=True)
        cls.records=[]
        try:
            for row in j.db.execute("SELECT * FROM events ORDER BY id"):
                cls.records.append(row)
                if json.loads(row[1])["kind"]=="commit":
                    break
        finally:
            j.close()

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def copy(self,n):
        folder=self.root/uid()
        j=Journal(folder,create=True)
        for log in (ROOT/"stream").glob("*.err"):
            (folder/log.name).write_bytes(log.read_bytes())
        j.db.executemany("INSERT INTO events VALUES(?,?,?,?,?)",self.records[:n])
        j.db.commit()
        return folder,j

    def history(self,folder,recover):
        j=Journal(folder,readonly=not recover)
        try:
            h=History(folder,self.plan)
            h.validate(j,recover)
            return h
        finally:
            j.close()

    def test_prefix(self):
        kinds=[json.loads(r[1])["kind"] for r in self.records]
        for n in [1,2,3,kinds.index("observe")+1,kinds.index("physics")+1,
                  len(kinds)-3,len(kinds)-2,len(kinds)-1,len(kinds)]:
            folder,j=self.copy(n)
            j.close()
            h=self.history(folder,True)
            self.assertFalse(h.closed)
            self.assertEqual(h.index,int(n>=len(kinds)-1))
            if 3<=n<len(kinds)-1:
                self.assertEqual(h.results[0]["summary"]["status"],"INTERRUPTED")
                j=Journal(folder)
                try:
                    list(j.records())
                    session=dict(session=uid(),python=str(Path("missing.exe").absolute()),pid=os.getpid())
                    j.append(None,"session",session)
                    b=header(self.plan,0,session,h.prior,uid(),uid())
                    j.append(b["attempt"],"begin",b)
                finally:
                    j.close()
                other=self.history(folder,True)
                self.assertEqual(other.results[1]["prior"],h.prior)
                self.assertNotEqual(h.prior,other.prior)
                self.assertEqual(other.totals()["attempts"],2)
            print("TEST_ONLY",n,kinds[n-1],h.index,h.totals()["ticks"])

    def test_rejections(self):
        for key in ["seed","missing","duplicate","reservation"]:
            plan=copy.deepcopy(self.plan)
            if key=="seed":
                plan["schedule"]["VAL00"]["seed"]+=1
            elif key=="missing":
                plan["cases"].pop()
            else:
                plan["cases"][1]="VAL00" if key=="duplicate" else "TEST_ONLY_RESERVED"
            with patch.object(v,"read",return_value=plan),patch.object(v,"registration",return_value=self.plan):
                with self.assertRaises(ValueError):
                    v.checked(self.root)
        for change in ["model","worker","tick","camera","hash","previous","closed"]:
            folder,j=self.copy(3)
            try:
                list(j.records())
                if change=="closed":
                    j.append(None,"closed",{})
                else:
                    for _,raw,w,i,_ in self.records[3:12]:
                        r=json.loads(raw)
                        x=r["value"]
                        if change=="model" and r["kind"]=="load":
                            x["meta"]["checkpoint"]="wrong"
                        if change=="worker" and r["kind"]=="ready":
                            x["data"]["pid"]=0
                        if change=="tick" and r["kind"]=="observe":
                            x["step"]+=1
                        if change=="camera":
                            w,i=i,w
                        frames=[g.rgb(w),g.rgb(i)] if w else None
                        if change=="previous" and r["kind"]=="load":
                            j.head="wrong"
                        j.append(r["attempt"],r["kind"],x,frames)
                    if change=="hash":
                        with j.db:
                            j.db.execute("UPDATE events SET hash='wrong' WHERE id=3")
            finally:
                j.close()
            with self.assertRaises(ValueError,msg=change) as error:
                self.history(folder,True)
            print("reject",change,error.exception)

    def test_worker_and_closed(self):
        root=self.root/"worker"
        root.mkdir()
        g.write(root/"registration.json",self.plan)
        with patch.object(v,"checked",return_value=self.plan):
            with self.assertRaisesRegex(RuntimeError,"Control stopped"):
                v.run(root,root/"absent.exe")
        h=self.history(root/"stream",False)
        self.assertEqual(h.results[0]["summary"]["status"],"SYSTEM_ERROR")
        self.assertEqual(h.totals()["ticks"],0)

        with self.assertRaisesRegex(ValueError,"unfinished"):
            with patch.object(g,"checked",return_value=self.plan):
                g.analyze(root)

        small=dict(self.plan,mode="TEST_ONLY",run=uid(),cases=["VAL00"])
        other=self.root/"single"
        other.mkdir()
        with patch.object(v,"checked",return_value=small):
            with self.assertRaisesRegex(RuntimeError,"Control stopped"):
                v.run(other,other/"absent.exe")
            v.run(other,other/"absent.exe",True)
            db=other/"stream/events.db"
            original=g.digest(db)
            with self.assertRaisesRegex(ValueError,"closed"):
                v.run(other,other/"absent.exe",True)
            self.assertEqual(g.digest(db),original)

    def test_before_publication(self):
        result=g.read(ROOT/"attempts.json")
        groups=g.read(ROOT/"episodes.json")
        for k in ("n","d","rate"):
            bad=copy.deepcopy(result)
            bad["rates"]["e2e"][k]+=1
            with self.assertRaisesRegex(ValueError,"first-attempt denominators"):
                g.source_check(ROOT,self.plan,bad,groups)
        bad=copy.deepcopy(groups)
        face=bad["ACT"][0]["faces"]
        face[1]=groups["EXPERT"][0]["faces"][1] if face[1] is None else None
        with self.assertRaisesRegex(ValueError,"measured faces"):
            g.source_check(ROOT,self.plan,result,bad)
        swapped=copy.deepcopy(groups)
        swapped["ACT"][0]["faces"]=list(reversed(groups["EXPERT"][0]["faces"]))
        with self.assertRaisesRegex(ValueError,"measured faces"):
            g.source_check(ROOT,self.plan,result,swapped)

    def test_protocol(self):
        p=g.read(ROOT/"verified/protocol.json")
        for field in ("counts","seeds","selection"):
            bad=copy.deepcopy(p)
            bad[field]=[]
            path=self.root/(field+".json")
            g.write(path,bad)
            with self.assertRaises(ValueError):
                g.write(path,p)

