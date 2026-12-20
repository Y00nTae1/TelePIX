"""Read-only native observer. No simulation, input injection or interpolation."""
import argparse
import ctypes
import io
import json
from pathlib import Path
import sqlite3
import textwrap
import time
import tkinter as tk

from PIL import Image,ImageDraw,ImageFont,ImageTk
from sim.g7_store import canonical,sha,uid
from sim.g3_raw import require


def alive(pid):
    if not pid:
        return False
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=ctypes.c_void_p
    handle=kernel.OpenProcess(0x100000,False,pid)
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(ctypes.c_void_p(handle),0)==258
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def status(mode,finished,connected,age,has_frame):
    if mode=="REPLAY":
        return "RECORDED"
    if finished:
        return "ENDED"
    if not connected:
        return "DISCONNECTED"
    if age>2:
        return "STALE"
    return "RUNNING" if has_frame else "CONNECTING"


def values(x):
    return "null" if x is None else "  ".join(f"{n:+.5f}" for n in x)


class Viewer:
    def __init__(self,args):
        self.root=args.run
        self.mode=args.mode.upper()
        self.start=args.start
        require(not self.start or self.mode=="REPLAY","seek only in replay")
        self.db=None
        self.out=args.save or self.root.parent/("view_"+uid())
        self.out.mkdir(parents=True)
        import os,sys
        for family in ("tcl","tk"):
            lib=Path(sys.prefix)/"Library/lib"/(family+"8.6")
            if lib.is_dir():
                os.environ[family.upper()+"_LIBRARY"]=str(lib)
        self.window=tk.Tk()
        self.window.title("TelePIX G7 "+self.mode+(" / "+self.start if self.start else ""))
        self.panel=tk.Label(self.window,borderwidth=0)
        self.panel.pack()
        self.window.protocol("WM_DELETE_WINDOW",self.close)
        self.font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",15)
        self.big=ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf",21)
        self.index=0
        self.session={}
        self.plan={}
        self.pid=None
        self.closed=False
        self.last=0
        self.prev=None
        self.reset({})
        self.window.after(1,self.update)

    def close(self):
        if self.db:
            self.db.close()
        self.window.destroy()

    def reset(self,b):
        self.begin=b
        self.frame=self.action=self.capture=self.choice=self.goal=self.error=self.result=None
        self.bstate=self.cstate="NOT CALLED"
        self.score=None
        self.driven=False
        self.count=0
        self.pics=[]
        self.obs={}
        self.stage=self.phase=None
        self.tick=self.simtime=None
        self.kind="waiting"
        self.frame_step=None
        self.frame_source=None

    def accept(self,r,w,v):
        kind=r["kind"]
        data=r["value"]
        self.index=r["id"]
        self.last=r["wall"]
        if kind=="plan":
            self.plan=data
        elif kind=="session":
            self.pid=data["pid"]
            self.reset({})
        elif kind=="begin":
            self.reset(data)
        elif kind=="closed":
            self.closed=True
        elif kind=="interrupted":
            self.action=None
            self.result="INTERRUPTED"
            if self.goal is not None:
                self.cstate="INTERRUPTED / "+self.cstate
        elif kind!="commit":
            m=data["meta"]
            self.stage=data["stage"]
            self.phase=data["phase"]
            self.tick=data["step"]
            self.simtime=data["time"]
            if self.stage=="B":
                self.bstate={"load":"LOAD","ready":"READY","B_request":"REQUESTED",
                             "B_result":"RESPONSE","decision":"PUBLISHED","error":"ERROR"}.get(kind,self.bstate)
                if kind=="B_result":
                    self.score=data["data"]["result"]["score"]
            if kind=="goal":
                self.cstate="GOAL RECEIVED / WAITING"
            if self.stage=="C":
                self.cstate={"load":"LOADING","ready":"READY","action":"COMMAND"}.get(kind,self.cstate)
                if kind=="physics" and data["data"]["ticks"]:
                    self.driven=True
                    self.cstate="PHYSICS"
                if kind=="end" and not self.error:
                    self.cstate="ENDED / "+m["status"]
                if kind=="error":
                    self.cstate="ERROR / "+self.cstate
            if kind in ("observe","capture"):
                require(r["images"]==[sha(w),sha(v)],"frame SHA")
                self.pics=[Image.open(io.BytesIO(b)).convert("RGB") for b in (w,v)]
                self.frame=m["frame_id"]
                self.frame_step=m.get("step",self.tick)
                self.frame_source=m.get("source","ACT")
                self.obs=m if kind=="observe" else {}
                self.action=None
                if kind=="capture":
                    self.count+=1
                    self.capture=m["capture_id"]
            elif kind=="action":
                self.action=m
            elif kind=="physics":
                self.action=None
                if data["data"]["ticks"]:
                    p=data["data"]["ticks"][-1]
                    self.tick,self.simtime=p["tick"],p["time"]
            elif kind=="decision":
                self.choice=m
            elif kind=="goal":
                self.goal=m["goal"]
            elif kind=="error":
                self.action=None
                self.error=data["data"]["exception"]+": "+data["data"]["message"]
            elif kind=="end":
                self.result=m["status"]
                self.action=None
        self.kind=kind

    def draw(self,save=False):
        state=status(self.mode,self.closed,alive(self.pid),time.time()-self.last,self.frame is not None)
        if self.error and state not in ("STALE","DISCONNECTED"):
            state="ERROR"
        visible=state not in ("STALE","DISCONNECTED","ERROR")
        cmd=self.action if visible else None
        source=self.mode if self.mode=="REPLAY" or state in ("RUNNING","ENDED","ERROR") else "N/A"
        b=self.begin
        past=(not visible or self.frame_step!=self.tick or self.result or self.frame_source=="REPLAY EXPERT")
        info=f"{self.root.absolute()}/events.db   {self.error or ''}"
        lines=[]
        for line in info.splitlines():
            while line:
                n=min(100,len(line))
                while self.font.getlength(line[:n])>960:
                    n-=1
                lines.append(line[:n])
                line=line[n:]
        img=Image.new("RGB",(1010,max(719,610+22*len(lines))),"#101b2d")
        d=ImageDraw.Draw(img)
        def label(y,s,x=20,color="#e6ebf1",font=None):
            d.text((x,y),str(s),font=font or self.font,fill=color)
        label(10,f"TelePIX   /   G7      {source}    {state}     {self.plan.get('mode','')}   {b.get('case','')}     {self.result or ''}",
              color="#ffbd66" if state!="RUNNING" else "#63e4b5",font=self.big)
        label(48,f"Run  {self.plan.get('run')}       Episode  {b.get('episode')}      Seed  {b.get('input',{}).get('seed')}")
        label(72,f"Attempt  {b.get('attempt')}      Event  {self.index}   {self.kind}     Stage  {self.stage}     Phase  {self.phase}")
        label(105,"WORK     RGB 256 × 256",color="#84cdf9")
        label(105,"INSPECT     RGB 256 × 256",x=292,color="#84cdf9")
        for i,pic in enumerate(self.pics):
            img.paste(pic,(20+272*i,134))
        label(130,f"Recorded tick   {self.tick}    /    t   {self.simtime}",570)
        label(158,f"Frame   {self.frame_step}    {self.frame_source}   {'HISTORY' if past else ''}",570)
        label(186,f"Capture mask    {['00','10','11'][self.count]}",570)
        label(214,f"B   {self.bstate}   {self.score if self.score is not None else 'null'}   goal   {self.goal if self.goal is not None else 'null'}",570)
        label(242,f"C   {self.cstate}     driven={self.driven}",570)
        label(270,f"Observed gap (m)    {self.obs.get('q',[None]*7)[6]}",570)
        label(298,f"Frame ID    {self.frame}",570)
        label(326,f"Capture    {self.capture}",570)
        label(354,f"Decision    {self.choice and self.choice['decision_id']}",570)
        label(400,f"Observed q + gap (+ goal)     {values(self.obs.get('q'))}")
        label(426,f"Actuator ctrl at frame             {values(self.obs.get('ctrl'))}")
        label(452,f"Action   {cmd and cmd['action_id']}      {values(cmd and cmd['target'])}")
        for i,(key,value) in enumerate(self.plan.get("models",{}).items()):
            label(483+23*i,f"{key}   SHA256    {value}",color="#9db8cf")
        group=("STORED EXPERT HANDOFF / NOT E2E" if b.get("case","").startswith("LINK") else
               "TEST_ONLY / NOT E2E" if self.plan.get("mode")=="TEST_ONLY" else "ACT E2E / DEV" if b else "N/A")
        label(559,group,color="#ffbd66",font=self.big)
        label(559,"Evaluation only  /  metrics.json after verification",x=545,color="#84cdf9")
        for i,s in enumerate(lines):
            label(589+22*i,s,color="#ffbd66")
        self.photo=ImageTk.PhotoImage(img)
        self.panel.config(image=self.photo)
        if save or state!=self.prev:
            name=f"{self.index:06}_{b.get('case')}_{self.kind}_{state}.png"
            if not (self.out/name).exists():
                img.save(self.out/name)
                print(canonical(dict(source=source,status=state,scope=group,policy_mode=self.frame_source,step=self.tick,
                          sim_time=self.simtime,frame_id=self.frame,frame_step=self.frame_step,
                          action_id=cmd and cmd["action_id"],capture_id=self.capture,decision=self.choice,
                          goal=self.goal,B=self.bstate,score=self.score,C=self.cstate,driven=self.driven,stage=self.stage,wall=time.time(),file=str(self.out/name))),flush=True)
        self.prev=state

    def update(self):
        try:
            if not self.db and (self.root/"events.db").exists():
                self.db=sqlite3.connect((self.root/"events.db").absolute().as_uri()+"?mode=ro",uri=True,timeout=.1)
            if self.db and self.start:
                raw,h=self.db.execute("SELECT raw,hash FROM events WHERE id=1").fetchone()
                require(sha(raw.encode())==h,"plan")
                self.plan=json.loads(raw)["value"]
                self.index=self.db.execute("SELECT id FROM events WHERE json_extract(raw,'$.kind')='begin' AND json_extract(raw,'$.value.case')=? ORDER BY id LIMIT 1",(self.start,)).fetchone()[0]-1
                self.start=None
            if self.db:
                # Read the actual last tick, including truncated actions.
                items=self.db.execute("SELECT * FROM events WHERE id>? AND json_extract(raw,'$.kind') NOT IN ('chunk','request') ORDER BY id LIMIT ?",(self.index,4 if self.mode=="REPLAY" else 300)).fetchall()
                for idx,raw,w,v,h in items:
                    require(h==sha(raw.encode()),"event hash")
                    r=json.loads(raw)
                    prior=self.driven
                    self.accept(r,w,v)
                    if self.kind=="transition":
                        self.action=None
                    key=self.kind in ("capture","decision","goal","error","end","closed","interrupted")
                    key=key or self.kind=="B_result" or self.stage=="C" and (self.kind in ("load","ready") or prior!=self.driven)
                    first=self.kind=="action" and (self.tick==0 or self.goal is not None and self.action["seq"] and self.obs.get("frame_id")==self.capture_id_frame())
                    if key or first or (self.kind=="action" and self.tick%500==0):
                        self.draw(True)
                    if self.mode=="REPLAY" and (key or self.kind=="action"):
                        self.window.after(900 if key or first else 24,self.update)
                        return
            self.draw()
            self.window.after(100,self.update)
        except sqlite3.OperationalError as e:
            print(repr(e),flush=True)
            self.draw()
            self.window.after(120,self.update)
        except Exception as e:
            self.error=repr(e)
            self.action=None
            self.draw(True)
            raise

    def capture_id_frame(self):
        return self.capture.rsplit("_",1)[0] if self.capture else None


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["live","replay"])
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--save",type=Path)
    parser.add_argument("--start")
    viewer=Viewer(parser.parse_args())
    viewer.window.mainloop()



