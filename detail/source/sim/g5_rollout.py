"""Physical ACT-Scan. Binary pipe transports only images, state and protocol headers."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import traceback
from uuid import uuid4

import numpy as np
from PIL import Image

from sim.g3_raw import require
from sim.g3_split import digest, read_json, write_json

PROTOCOL = "scan-v1"
PHASES = ("settle", "approach", "grasp", "transport", "capture1", "rotate", "capture2")
MINIMUM = (21, 57, 71, 39, 5, 176, 5)
PIXELS = 2 * 256 * 256 * 3
BODY = PIXELS + 7*4
ROOT = Path(__file__).resolve().parents[1]


def packet(header, data=b""):
    meta = json.dumps(header, allow_nan=False, separators=(",", ":")).encode()
    return struct.pack("!II", len(meta), len(data)) + meta + data


def receive(stream):
    raw = stream.read(8)
    if not raw:
        raise EOFError("Pipe closed")
    require(len(raw) == 8, "Truncated header")
    n, m = struct.unpack("!II", raw)
    require(0 < n <= 16384 and m in (BODY, 0), "Invalid packet length")
    header = stream.read(n)
    data = stream.read(m)
    require(len(header) == n and len(data) == m, "Truncated response")
    return json.loads(header), data


def encode(frames, state):
    rgb = np.asarray(frames)
    q = np.asarray(state, dtype="<f4")
    require(rgb.dtype == np.uint8 and rgb.shape == (2, 256, 256, 3) and
            all(x.any() for x in rgb) and q.shape == (7,) and np.isfinite(q).all(), "Invalid observation")
    return rgb.tobytes()+q.tobytes()


def worker(checkpoint, nonce):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from sim.g5_policy import predict, STATE, VIEWS, CONFIG
    from sim.g5_train import selected, initialize
    stream = sys.stdout.buffer
    sys.stdout = sys.stderr
    def audit(event,args):
        if event != "open" or not isinstance(args[0], (str,bytes)):
            return
        filename = Path(os.fsdecode(args[0]))
        if (filename.name in ("schedule.json","placements.json","test-reservation.json","initial.json")
                or filename.suffix in (".jsonl",".parquet",".zip")
                or filename.stem in ("expert","expert_evaluation","env","g5_eval","robot")
                or "raw" in filename.parts):
            raise PermissionError("Policy file boundary: "+str(filename))
    sys.addaudithook(audit)
    initialize()
    model, processor, marker = selected(checkpoint, "cuda")
    handshake = dict(protocol=PROTOCOL, nonce=nonce, sha=marker["sha256"], config=digest(CONFIG))
    stream.write(packet(handshake))
    stream.flush()
    number = 0
    episode = None
    step = -1
    while True:
        try:
            h, body = receive(sys.stdin.buffer)
        except EOFError:
            break
        number += 1
        require(h["nonce"] == nonce and h["seq"] == number and len(body)==BODY and
                h["hash"]==hashlib.sha256(body).hexdigest(), "Incorrect request")
        if h["episode"] != episode:
            require(h["step"] == 0 and h["reset"], "Unreset episode")
            episode = h["episode"]
            step = -1
        require(h["step"] > step and h["step"] % 25 == 0, "Stale request")
        step = h["step"]
        if h["reset"]:
            model.reset()
        frames = np.frombuffer(body[:PIXELS], np.uint8).reshape(2, 256, 256, 3)
        state = torch.from_numpy(np.frombuffer(body[PIXELS:], "<f4").copy()).reshape(1,7)
        obs = {k:torch.from_numpy(f.copy()).permute(2,0,1).contiguous()[None].float()/255
               for k,f in zip(VIEWS,frames)}
        obs[STATE] = state
        z = predict(model, {k:v.cuda() for k,v in processor.manual(obs).items()}).cpu()
        y = processor.undo(z)
        stream.write(packet(dict(request=h, prediction=z.tolist(), actions=y.tolist())))
        stream.flush()


def checked(reply, header):
    msg, data = reply
    require(not data and msg["request"] == header and set(msg)=={"request","prediction","actions"},
            "Stale reply")
    for key in ("prediction", "actions"):
        a = np.asarray(msg[key])
        require(a.dtype.kind == "f" and a.shape==(1,20,7) and np.isfinite(a).all(), "Invalid ACT reply")
    return msg


class Client:
    def __init__(self, python, checkpoint, folder):
        self.nonce = uuid4().hex
        self.count = 0
        self.pool = ThreadPoolExecutor(1)
        self.stderr = (folder/(self.nonce+".err")).open("xb")
        self.p = subprocess.Popen([str(python), "-B", "-u", "-m", "sim.g5_rollout",
                                   str(checkpoint), self.nonce], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.stderr)
        try:
            h, body = self.pool.submit(receive,self.p.stdout).result(120)
            require(not body and h==dict(protocol=PROTOCOL,nonce=self.nonce,sha=digest(checkpoint),
                                           config=digest(ROOT/"configs/g5.json")), "Handshake mismatch")
            self.handshake = h
        except BaseException:
            self.close(True)
            raise

    def exchange(self, request):
        self.p.stdin.write(request)
        self.p.stdin.flush()
        return receive(self.p.stdout)

    def query(self, token, step, frames, state, reset):
        data = encode(frames, state)
        self.count += 1
        h = dict(nonce=self.nonce, episode=token, seq=self.count, step=step, reset=reset,
                 hash=hashlib.sha256(data).hexdigest())
        t = time.perf_counter()
        try:
            msg = checked(self.pool.submit(self.exchange,packet(h,data)).result(10), h)
            dt = time.perf_counter()-t
            require(dt <= 10 and self.p.poll() is None, "Late or disconnected")
            return dict(**msg, seconds=dt)
        except BaseException:
            self.close(True)
            raise

    def close(self, abort=False):
        if self.stderr.closed:
            return
        if abort and self.p.poll() is None:
            self.p.kill()
        try:
            self.p.stdin.close()
        except BrokenPipeError:
            if not abort:
                raise
        try:
            self.p.wait(15)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
            abort=True
            print('ACT shutdown timeout',file=sys.stderr)
        self.pool.shutdown(wait=True)
        self.p.stdout.close()
        self.stderr.close()
        if not abort:
            require(self.p.returncode==0, "ACT process failed")


class Transition:
    """Observes completed control periods only. Never generates or edits targets."""
    def __init__(self):
        self.limits = read_json(ROOT/"configs/g2.json")["timeout"]
        self.index = self.count = self.stable = self.lost = 0
        self.phase = PHASES[0]

    def advance(self, velocity, error, gap):
        self.count += 1
        self.stable = self.stable+1 if velocity <= .03 and error <= .02 else 0
        held = .035 <= gap <= .045
        self.lost = self.lost+1 if self.index>2 and not held else 0
        event = dict(phase=self.phase, count=self.count, stable=self.stable, held=bool(held),
                     lost=self.lost, velocity=velocity, error=error, gap=gap)
        if self.lost >= 5:
            self.phase = "LOST"
        elif self.count>=MINIMUM[self.index] and self.stable>=5 and (self.index<2 or held):
            self.index += 1
            self.phase = PHASES[self.index] if self.index<len(PHASES) else "SCAN_ENDED"
            self.count = self.stable = 0
        elif self.count >= 20*self.limits[self.phase]:
            self.phase = "TIMEOUT"
        return dict(**event, next_phase=self.phase)


def native(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value))


def emit(file, row):
    with file.open("a", encoding="utf8") as stream:
        print(json.dumps(row, default=native, allow_nan=False, separators=(",",":")), file=stream)


def measured(env):
    from sim.robot import gap
    return np.r_[env.d.qpos[:6],gap(env.m,env.d)]


def physical(env, before, bias):
    """One-way evaluation and control trace. No returned field feeds the controller."""
    import mujoco as mj
    m,d = env.m,env.d
    contacts = []
    for i,c in enumerate(d.contact):
        force = np.empty(6)
        mj.mj_contactForce(m,d,i,force)
        a,b = map(int,c.geom)
        contacts.append([a,b,float(force[0])])
    return dict(tick=env.tick, time=d.time, ctrl_before=before, ctrl=d.ctrl.copy(), bias=bias,
                applied=d.qfrc_applied[:6].copy(), qpos=d.qpos.copy(), qvel=d.qvel.copy(),
                warnings=d.warning.number.copy(), gap=measured(env)[6], contacts=contacts,
                pads=np.mean([d.geom(side+"_pad"+i).xpos for side in ("left","right") for i in ("1","2")],0),
                flange=d.site("flange").xmat.copy(), part=d.body("part").xmat.copy())


def save_frames(folder, frames, frame_id):
    paths = {}
    require(len(frames)==2, "Missing view")
    for name,img in zip(("work","inspect"), frames):
        require(img.shape==(256,256,3) and img.dtype==np.uint8 and img.any(), "Missing frame")
        p=folder/f"{frame_id}_{name}.png"
        with p.open("xb") as f:
            Image.fromarray(img).save(f,format="PNG",compress_level=1)
        paths[name]=dict(path=p.name,sha256=digest(p))
    return paths


def allowed(m,y):
    return bool(np.isfinite(y).all() and 0<=y[6]<=1 and
                (y[:6]>=m.jnt_range[:6,0]).all() and (y[:6]<=m.jnt_range[:6,1]).all())


def failure(exc, **record):
    record.update(reason=repr(exc), traceback=traceback.format_exc(), wall=time.time())
    record["record_sha"]=hashlib.sha256(json.dumps(record,sort_keys=True,allow_nan=False,default=native).encode()).hexdigest()
    return record


def episode(env, client, folder, assignment, run_id):
    from sim.robot import step
    token = uuid4().hex
    m,d=env.m,env.d
    fsm=Transition()
    queue=deque()
    reset=True
    captures=[]
    common=dict(run=run_id,episode=env.episode,attempt=folder.name,seed=assignment["seed"],
                policy_mode="ACT",decision_id=None,B="NOT_IMPLEMENTED",Sort="NOT_IMPLEMENTED",
                source="REPLAY", checkpoint=client.handshake["sha"])
    write_json(folder/"context.json",dict(**common,token=token,assignment=assignment,handshake=client.handshake,
                                          initial=d.qpos.tolist(),joint_limits=m.jnt_range[:6].tolist()))
    start=time.perf_counter()
    status="RUNNING"
    reason=None
    latest=None
    try:
        while fsm.phase in PHASES:
            position="observe"
            frames=env.images()
            fid=f"{env.episode}_{env.tick}"
            state=measured(env)
            latest=dict(**common,frame_id=fid,step=env.tick,sim_time=d.time,phase=fsm.phase,
                        q=state[:6],gap=state[6],ctrl=d.ctrl.copy(),qvel=d.qvel[:6].copy(),
                        capture_id=None,chunk=None,action_id=None)
            position="images"
            latest["images"]=save_frames(folder,frames,fid)
            position="query"
            require(client.p.poll() is None, "ACT disconnected")
            if not queue:
                reply=client.query(token,env.tick,frames,state,reset)
                reset=False
                chunk=reply["request"]["seq"]
                emit(folder/"chunks.jsonl",dict(**reply,frame_id=fid,chunk=chunk))
                queue.extend(enumerate(np.array(reply["actions"][0][:4])))
            offset,y=queue.popleft()
            latest.update(action_id=f"{env.episode}_{env.tick}",chunk=chunk,offset=offset,
                          target=y,saturated=np.abs(y[:6]-d.ctrl[:6])>.002)
            if not allowed(m,y):
                status="PHYSICAL_FAIL"
                reason="OUT_OF_RANGE"
                latest.update(applied=0,discarded=len(queue),status=status,reason=reason)
                emit(folder/"cycles.jsonl",latest)
                break
            position="request"
            emit(folder/"requests.jsonl",latest)
            position="apply"
            ticks=[]
            try:
                for _ in range(25):
                    require(client.p.poll() is None,"ACT disconnected")
                    before=d.ctrl.copy()
                    bias=d.qfrc_bias[:6].copy()
                    t=d.time
                    try:
                        step(m,d,y[:6],y[6],n=1)
                    finally:
                        if d.time>t:
                            env.tick+=1
                            ticks.append(physical(env,before,bias))
            finally:
                for row in ticks:
                    row["action_id"]=latest["action_id"]
                with (folder/"physics.jsonl").open("a",encoding="utf8") as stream:
                    for row in ticks:
                        print(json.dumps(row,default=native,allow_nan=False,separators=(",",":")),file=stream)
                latest.update(applied=len(ticks),after_step=env.tick,after_time=d.time,
                              after_q=measured(env),after_ctrl=d.ctrl.copy())
            position="transition"
            event=fsm.advance(float(np.max(np.abs(d.qvel[:6]))),
                              float(np.max(np.abs(d.qpos[:6]-y[:6]))),float(measured(env)[6]))
            latest.update(event=event,discarded=0,status="RUNNING")
            if event["phase"]!=fsm.phase:
                latest["discarded"]=len(queue)
                queue.clear()
                reset=True
                if event["phase"] in ("capture1","capture2") and fsm.phase in ("rotate","SCAN_ENDED"):
                    cap=f"{env.episode}_{env.tick}_capture"
                    position="capture"
                    capframes=env.images()
                    images=save_frames(folder,capframes,cap)
                    captures.append(dict(capture_id=cap,step=env.tick,frame_id=cap,images=images,
                                         face=len(captures)+1,time=d.time))
                    latest["capture_id"]=cap
                    emit(folder/"captures.jsonl",captures[-1])
                if fsm.phase not in PHASES:
                    status={"TIMEOUT":"TIMEOUT","LOST":"PHYSICAL_FAIL","SCAN_ENDED":"SCAN_ENDED"}[fsm.phase]
                    reason=None if status=="SCAN_ENDED" else fsm.phase
                    latest.update(status=status,reason=reason)
            position="cycle"
            emit(folder/"cycles.jsonl",latest)
    except Exception as exc:
        status="SYSTEM_ERROR"
        reason=repr(exc)
        failure_row=failure(exc,**common,position=position,step=env.tick,sim_time=d.time,
                            phase=fsm.phase,latest=latest,error=reason,discarded=len(queue),
                            status="DISCONNECTED" if client.p.poll() is not None else "ERROR")
        emit(folder/"error.jsonl",failure_row)
    finally:
        queue.clear()
        np.savez(folder/"end.npz",qpos=d.qpos,qvel=d.qvel,act=d.act,ctrl=d.ctrl,time=d.time,
                 qacc_warmstart=d.qacc_warmstart,qfrc_applied=d.qfrc_applied)
    result=dict(**common,step=env.tick,sim_time=d.time,status=status,reason=reason,phase=fsm.phase,
                seconds=time.perf_counter()-start,captures=len(captures))
    if status=="SYSTEM_ERROR":
        result["error_sha"]=failure_row["record_sha"]
    write_json(folder/"end.json",result)
    return result


def rollout(args):
    import msvcrt
    # A second simulator cannot own the generated XML in this worktree.
    with (ROOT/"artifacts/g1/generated/g5.lock").open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run_schedule(args)
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def run_schedule(args):
    from sim.env import Environment
    require(digest(args.schedule)=="dbeb101371122313fb45bee85d0923621f62a8bc1c95dbdf92efce12ade71c4e",
            "Unexpected schedule")
    schedule=read_json(args.schedule)
    require(len(schedule)==24, "Incomplete schedule")
    run=args.out.absolute()
    run.mkdir()
    pending=[dict(assignment=r,status="NOT_RUN",attempt=f"attempt_{i:02d}") for i,r in enumerate(schedule)]
    write_json(run/"initial.json",pending)
    runtime=uuid4().hex
    write_json(run/"run.json",dict(version=2,start=time.time(),runtime=runtime,schedule=digest(args.schedule),
                                   checkpoint=str(args.checkpoint),python_ml=str(args.python_ml)))
    client=None
    try:
        try:
            client=Client(args.python_ml,args.checkpoint,run)
        except Exception as e:
            write_json(run/"startup_error.json",failure(e,status="ERROR",run=runtime,action=None,position="startup"))
            raise
        for item in pending:
            placement=item["assignment"]
            folder=run/item["attempt"]
            folder.mkdir()
            emit(run/"ledger.jsonl",dict(item,run=runtime,status="RUNNING",wall=time.time()))
            env=None
            try:
                if client is None:
                    client=Client(args.python_ml,args.checkpoint,run)
                env=Environment(ROOT/"configs/g1.json",folder,variant=placement["variant"],
                                seed=placement["seed"],inspect=False,
                                placement=tuple(placement[k] for k in ("x","y","yaw")))
                result=episode(env,client,folder,placement,runtime)
            except Exception as e:
                if (folder/"context.json").exists():
                    raise  # persistence failure after startup leaves an uncommitted prefix
                result=failure(e,run=runtime,attempt=item["attempt"],status="SYSTEM_ERROR",
                               position="initialization",episode=env.episode if env else None,
                               seed=placement["seed"],action=None)
                write_json(folder/"end.json",result)
            finally:
                if env:
                    env.close()
            if item==pending[0]:
                import shutil
                first=sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
                write_json(run/"first.json",dict(bytes=first,ticks=result.get("step"),
                                                 free=shutil.disk_usage(run).free,time=time.time()))
            emit(run/"ledger.jsonl",result)
            print(json.dumps(result),flush=True)
            if result["status"]=="SYSTEM_ERROR" and client:
                client.close(True)
                client=None
    finally:
        if client:
            client.close()


if __name__=="__main__":
    worker(Path(sys.argv[1]),sys.argv[2])

