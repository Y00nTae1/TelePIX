"""One registry, one SQLite append stream. An observed begin always consumes its unit."""
from collections import Counter
import os
from pathlib import Path
import shutil
import time
import json

from sim.g7_store import Journal,canonical,sha,issued,uid,exact,require
from sim.g7_session import Reader
from sim.g7_run import EndPrefix
from sim.g9_trials import factory,needs
from sim.g9_inputs import CFG,PROTOCOL,read,put


def design(samples,train,dev):
    spec=read(PROTOCOL)
    subset=set()
    for v in range(3):
        subset.update([x["index"] for x in samples if x["variant"]==v][:4])
    units=[]
    rows=[]
    def add(kind,key=None,**args):
        units.append(dict(index=i,key=key or kind,kind=kind,**args))
    def link(condition,source,**args):
        rows.append(dict(index=i,condition=condition,source=source,**args))
    for x in samples:
        i=x["index"]
        add("act")
        for c in ("A-2","C-3","AB-2"):
            link(c,"act")
    for x in samples:
        i=x["index"]
        add("expert")
        for c in ("A-0","AB-1"):
            link(c,"expert" if c=="A-0" else "both")
        for n in ("repeat1","repeat2","both","single1","single2","double1","double2"):
            add(n)
        for c,k in zip(("0","1","2","3a","3b","4"),("both","single1","single2","double1","double2","both")):
            link("B-"+c,k)
        if i not in subset:
            continue
        for mm,goal in spec["C_commands"]:
            base=f"mm{mm}" if mm else "expert"
            if mm and not goal:
                add("mm",base,mm=mm)
            key=f"{base}G{goal}"
            add("sort",key,base=base,goal=goal)
            link("C-2" if mm else "C-1",key,mm=mm,goal=goal)
        for deg in spec["selection"]["primary"]+spec["selection"]["stress"]:
            base=f"deg{deg}" if deg else "expert"
            if deg:
                add("deg",base,deg=deg)
                add("angle","B"+base,base=base)
            link("EXP4-3","B"+base if deg else "both",deg=deg,base=base)
    for rec in train:
        i=rec["input"]["index"]
        link("A-1","train")
    require(len({(u["index"],u["key"]) for u in units})==len(units),"duplicate unit")
    if not dev:
        counts=Counter(r["condition"] for r in rows)
        exact({"A-3":0,**counts},spec["counts_by_condition"],"denominators")
        require(len(subset)==12 and len(rows)==1268,"design")
    return dict(samples=samples,S=sorted(subset),units=units,rows=rows)


def control(row,kind,attempt=None):
    require(row["kind"]==kind and row["attempt"]==attempt and row["images"] is None,"expected "+kind)
    return row["value"]


def result(trial):
    try:
        return "commit",trial.execute()
    except EndPrefix:
        return "interrupted",dict(status="INTERRUPTED",ticks=trial.ticks,unrecorded_possible=True,
            pending=trial.next_event,calls=trial.calls,decision=trial.response,goal=trial.goal,captures=len(trial.caps))


class History:
    def __init__(self,root,plan,observer=None):
        self.root=root
        self.plan=plan
        self.seen=set()
        self.cache={}
        self.current=None
        self.session=None
        self.clients={}
        self.finished=[]
        self.closed=False
        self.observer=observer
        self.count=len(plan["design"]["units"])

    def unique(self,k):
        require(issued(k) and k not in self.seen,"duplicate identity")
        self.seen.add(k)

    def next(self):
        task=self.plan["design"]["units"][len(self.finished)]
        if self.current!=task["index"] or task["kind"]=="expert":
            self.cache={}
            self.current=task["index"]
        return task

    def header(self,task,attempt,episode):
        deps={n:self.cache[n]["id"] for n in needs(task)}
        return dict(run=self.plan["run"],ordinal=len(self.finished),task=task,attempt=attempt,episode=episode,
                    case=task["key"],input=self.plan["design"]["samples"][task["index"]],dependencies=deps,**self.session)

    def totals(self):
        return dict(units=len(self.finished),ticks=sum(r["summary"]["ticks"] for r in self.finished),
                    status=dict(Counter(r["summary"]["status"] for r in self.finished)),
                    order=[r["attempt"] for r in self.finished])

    def session_start(self,s):
        self.unique(s["session"])
        require(type(s["pid"]) is int and s["pid"]>0,"pid")
        exact(s,dict(pid=s["pid"],session=s["session"],python=self.plan["python"],session_start=len(self.finished)),"session")
        self.session=s
        self.clients.clear()

    def validate(self,j,recover=False):
        r=Reader(j)
        if not j.seq:
            exact(control(r.take(),"registration"),self.plan,"registry")
        while r.peek():
            require(not self.closed,"closed")
            if self.finished:
                require(self.finished[-1]["summary"]["status"]!="SYSTEM_ERROR","continued after error")
            row=r.take()
            if row["kind"]=="closed":
                require(len(self.finished)==self.count,"early close")
                exact(control(row,"closed"),self.totals(),"totals")
                self.closed=True
                continue
            require(len(self.finished)<self.count,"excess units")
            if row["kind"]=="session":
                self.session_start(control(row,"session"))
                continue
            require(self.session is not None,"session")
            task=self.next()
            missing=[n for n in needs(task) if n not in self.cache]
            if missing:
                value=dict(task=task,attempt=None,summary=dict(status="NOT_RUN",missing=missing,ticks=0))
                exact(control(row,"missing"),value,"dependency")
            else:
                k=row["attempt"]
                v=control(row,"begin",k)
                self.unique(k)
                self.unique(v["episode"])
                exact(v,self.header(task,k,v["episode"]),"begin")
                if self.observer:
                    self.observer.start(v)
                trial=factory(v)(j,v,self.root,self.clients,r,self.observer,cache=self.cache)
                trial.unique=self.unique
                kind,summary=result(trial)
                value=dict(task=task,attempt=k,episode=v["episode"],summary=summary)
                if not r.peek():
                    require(recover,"unpublished")
                    j.append(k,kind,value)
                else:
                    exact(control(r.take(),kind,k),value,"publication")
                if self.observer:
                    self.observer.finish(value)
                if kind=="interrupted":
                    self.session=None
                elif summary["status"]!="SYSTEM_ERROR":
                    self.cache.update(trial.saved)
                if task["kind"]=="act":
                    self.clients.pop("B",None)
            self.finished.append(value)
            if self.observer:
                self.observer.accept(value)


def free(root):
    n=shutil.disk_usage(root).free
    require(n>(CFG["floorGiB"]+1)*2**30,"space")
    return n


def run(root,plan,resume=False):
    clients={}
    armed=root.parent/"armed.json"
    create=not (root/"events.db").exists()
    require(not (armed.exists() and create),"missing DB after registration")
    require(create or resume,"existing stream")
    if create and root.exists():
        require(not any(root.iterdir()),"nonempty")
    if create:
        root.mkdir(exist_ok=True)
    # A crash after SQLite creation but before DDL leaves an empty database.
    import sqlite3
    with sqlite3.connect(root/"events.db",timeout=10) as db:
        if db.execute("SELECT count(*) FROM sqlite_master").fetchone()==(0,):
            db.execute("CREATE TABLE events(id INTEGER PRIMARY KEY, raw TEXT NOT NULL, work BLOB, inspect BLOB, hash TEXT NOT NULL)")
    db.close()
    j=Journal(root)
    try:
        h=History(root,plan)
        guard=dict(run=plan["run"],registration=sha(canonical(plan).encode()))
        if not j.db.execute("SELECT count(*) FROM events").fetchone()[0]:
            require(not armed.exists(),"registered journal missing")
            j.append(None,"registration",plan)
        else:
            if armed.exists():
                exact(read(armed),guard,"registration lock")
            else:
                require(j.db.execute("SELECT count(*) FROM events").fetchone()[0]==1,"lost lock")
            h.validate(j,True)
        if not armed.exists():
            put(armed,guard)
        require(not h.closed,"already closed")
        if h.finished:
            require(h.finished[-1]["summary"]["status"]!="SYSTEM_ERROR","preserved system error")
        if len(h.finished)<h.count:
            s=dict(session=uid(),pid=os.getpid(),python=plan["python"],session_start=len(h.finished))
            j.append(None,"session",s)
            h.session_start(s)
        while len(h.finished)<h.count:
            task=h.next()
            before=free(root)
            print("unit",len(h.finished),canonical(task),before,flush=True)
            checkpoint=j.seq,j.head,j.wall
            t=time.perf_counter()
            missing=[n for n in needs(task) if n not in h.cache]
            if missing:
                j.append(None,"missing",dict(task=task,attempt=None,summary=dict(status="NOT_RUN",missing=missing,ticks=0)))
            else:
                v=h.header(task,uid(),uid())
                j.append(v["attempt"],"begin",v)
                out=factory(v)(j,v,root,clients,cache=h.cache).execute()
                if "B" in clients:
                    clients.pop("B").close(out["status"]=="SYSTEM_ERROR")
            j.seq,j.head,j.wall=checkpoint
            h.validate(j,True)
            summary=h.finished[-1]["summary"]
            print("published",canonical(dict(task=task,summary=summary,seconds=time.perf_counter()-t,
                    bytes=(root/"events.db").stat().st_size,free=free(root))),flush=True)
            require(summary["status"]!="SYSTEM_ERROR","system error")
        for c in clients.values():
            c.close()
        j.append(None,"closed",h.totals())
        print("closed",canonical(h.totals()),j.head,flush=True)
    finally:
        j.close()
        for c in clients.values():
            c.close(True)

