"""Durable, ordered attempts. No attempt is overwritten, including incomplete runs."""
import json
import os
from pathlib import Path
import shutil
import time

from sim.g3_raw import require
from sim.g3_split import digest
from sim.g7_inputs import CONFIG,SHAS,schedule
from sim.g7_run import Attempt,EndPrefix
from sim.g7_store import Journal,canonical,exact,issued,owner,uid


class Reader:
    def __init__(self,j):
        self.events=j.records(j.seq)
        self.current=None

    def peek(self):
        if self.current is None:
            self.current=next(self.events,None)
        return self.current

    def take(self):
        item=self.peek()
        require(item is not None,"missing record")
        self.current=None
        return item[0]


ARCHIVE=Path("workflow/evidence/G7/i/pre")
ARCHIVED_HEAD="1ec284b35eb2e121e189a3fe191d759be0c23a169fc47756ad08ff3c8b6041cc"


# Read-only evidence from freeze 1422edd4fc074634 and its independent execution.
R1_CODE={
    "act": "57a1f6c66d617c1815fc6c82b1ad107d2ae1d9f6382e3d6933de3907e3dca0a1",
    "inputs": "0ef5677a0f61602de3ecb59c3ed7c7f4f6d318914452073fccddf78ccd76d170",
    "run": "82a0442f7a6947397c100b7b0c90369f7e973832d4e1c2ecc6db9424cdf35642",
    "session": "3f960e9efea6534b717d77a3572a76e753e85e6101fe5fc4ad69b6a38402186b",
    "store": "c4889ecb6554e33d05b7af1573e1ade9cd542418ce81393208c1be65b71661cf"
}
R1_HEADS=[
    "1ec284b35eb2e121e189a3fe191d759be0c23a169fc47756ad08ff3c8b6041cc",
    "b7e2c202de16a076429d2ba7fb98b8c93c2a70ee2717a14e9c77c94c55a4e990",
    "007359f72faefdf9ef3add55a6ba42ba5642202065deb68a9f169fe1321f21c1",
    "6f0f64762bdba6c55bcf52fce729c9c732580d19ffd8c93ed43ae0ca97bfa089",
    "9b192ed6a8ee8d09be72cba53eb75c273b513ff6907ee707d05400f44f51cc5f",
    "c3a065ad1f0352b1ed65a61efb52b4db8710f196908d9e6bc8b7b13ec8525362",
    "722272e71d1cf30190dad3e5fdcbc14fdc31d6d406cb5f6381b6a3524f44f092",
    "d3729efa0ebe58e1e4bd457643fed2be1173b6a66e5b8a19b79319146377584f"
]


def version(folder):
    return {name:digest(folder/("g7_"+name+".py")) for name in ("act","inputs","run","session","store")}


def registration(run,mode):
    require(issued(run) and mode in ("DEV","TEST_ONLY"),"scope")
    assignments=schedule()
    cases=list(assignments) if mode=="DEV" else ["DEV00"]
    return dict(run=run,mode=mode,config=digest(CONFIG),models=SHAS,cases=cases,
                schedule={k:assignments[k] for k in cases},
                code=version(Path("sim")))


def header(plan,index,session,prior,attempt,episode):
    case=plan["cases"][index]
    return dict(run=plan["run"],case=case,input=plan["schedule"][case],episode=episode,attempt=attempt,
                session=session["session"],pid=session["pid"],python=session["python"],prior=prior)


class History:
    def __init__(self,root,plan):
        self.plan=plan
        self.index=0
        self.prior=None
        self.session=None
        self.root=root
        self.clients={}
        self.ids={plan["run"]}
        self.results=[]
        self.closed=False
        self.archived=False
        self.historical=False

    def session_start(self,value):
        self.unique(value["session"])
        require(type(value["pid"]) is int and value["pid"]>0 and Path(value["python"]).is_absolute(),"process")
        expected=dict(pid=value["pid"],session=value["session"],python=value["python"])
        if self.archived and self.results:
            expected["code"]=R1_CODE
        exact(value,expected,"session")
        self.clients.clear()
        self.session=value

    def unique(self,k):
        require(issued(k) and k not in self.ids,"reused identity")
        self.ids.add(k)

    def validate(self,j,recover=False,observer=None):
        r=Reader(j)
        if not j.seq:
            first=r.take()
            require(first["kind"]=="plan" and first["images"] is None and first["attempt"] is None,"plan")
            if first["value"]["code"]!=self.plan["code"]:
                require(not recover,"historical stream is read-only")
                self.historical=True
                self.archived=first["value"]["code"]!=R1_CODE
                exact(first["value"],dict(self.plan,code=version(ARCHIVE) if self.archived else R1_CODE),"archived plan")
                if self.archived and self.plan["mode"]=="DEV":
                    require(j.db.execute("SELECT hash FROM events WHERE id=5268").fetchone()==(ARCHIVED_HEAD,),"historical end")
            else:
                exact(first["value"],self.plan,"plan")
        while r.peek() is not None:
            require(not self.closed,"after close")
            row=r.take()
            v=row["value"]
            require(row["images"] is None,"control image")
            if row["kind"]=="session":
                require(row["attempt"] is None,"session attempt")
                self.session_start(v)
                continue
            if row["kind"]=="closed":
                require(row["attempt"] is None and self.index==len(self.plan["cases"]),"incomplete")
                exact(v,self.totals(),"totals")
                self.closed=True
                continue
            require(row["kind"]=="begin" and self.session and self.index<len(self.plan["cases"]),"begin")
            k=row["attempt"]
            self.unique(k)
            self.unique(v["episode"])
            exact(v,header(self.plan,self.index,self.session,self.prior,k,v["episode"]),"attempt")
            check=Attempt(j,v,self.root,self.clients,r,observer)
            check.unique=self.unique
            try:
                summary=check.execute()
                kind="commit"
            except EndPrefix:
                kind="interrupted"
                summary=dict(status="INTERRUPTED",ticks=check.ticks,unrecorded_possible=True,
                             pending=check.next_event,calls=check.calls)
            if self.archived and self.index==12:
                require(j.seq==5268 and j.head==ARCHIVED_HEAD and summary["status"]=="SYSTEM_ERROR" and
                        check.error["message"]=="pads" and check.calls==dict(A=0,B=0,C=0),"archived failure")
            value=dict(case=v["case"],attempt=k,prior=self.prior,summary=summary)
            if r.peek() is None:
                if not recover:
                    require(self.historical and j.head==ARCHIVED_HEAD,"unpublished attempt")
                    self.unpublished=value
                    break
                j.append(k,kind,value)
            else:
                marker=r.take()
                require(marker["kind"]==kind and marker["attempt"]==k and marker["images"] is None,"completion order")
                exact(marker["value"],value,"publication")
            self.results.append(value)
            self.clients.pop("B",None)
            if kind=="commit":
                self.index+=1
                self.prior=None
            else:
                self.prior=j.head
                self.session=None
                self.clients.clear()

        if self.historical:
            require(j.head in R1_HEADS,"unknown historical head")

    def totals(self):
        return dict(attempts=len(self.results),completed=self.index,
                    ticks=sum(x["summary"]["ticks"] for x in self.results),
                    order=[x["attempt"] for x in self.results])


def run(root,python,resume=False,test=False):
    with owner():
        j=Journal(root,create=not resume)
        clients={}
        try:
            mode="TEST_ONLY" if test else "DEV"
            if resume:
                plan=registration(json.loads(j.db.execute("SELECT raw FROM events WHERE id=1").fetchone()[0])["value"]["run"],mode)
            else:
                plan=registration(uid(),mode)
                j.append(None,"plan",plan)
            h=History(root,plan)
            if resume:
                h.validate(j,True)
                if h.closed:
                    print("Already closed",h.totals())
                    return
            session=dict(session=uid(),pid=os.getpid(),python=str(python.absolute()))
            j.append(None,"session",session)
            h.session_start(session)
            while h.index<len(plan["cases"]):
                checkpoint=j.seq,j.head,j.wall
                begin=header(plan,h.index,session,h.prior,uid(),uid())
                key=begin["attempt"]
                case=begin["case"]
                j.append(key,"begin",begin)
                t=time.perf_counter()
                print("begin",case,key,session,flush=True)
                outcome=Attempt(j,begin,root,clients).execute()
                if "B" in clients:
                    clients.pop("B").close(outcome["status"]=="SYSTEM_ERROR")
                j.seq,j.head,j.wall=checkpoint
                h.validate(j,True)
                print("published",case,canonical(outcome),time.perf_counter()-t,
                      (root/"events.db").stat().st_size,shutil.disk_usage(root).free,flush=True)
                if outcome["status"]=="SYSTEM_ERROR":
                    raise RuntimeError("Control stopped. Inspect error event before resume")
            j.append(None,"closed",h.totals())
        finally:
            j.close()
            for client in clients.values():
                client.close(True)
