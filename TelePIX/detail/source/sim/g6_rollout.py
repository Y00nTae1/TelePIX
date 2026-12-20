"""Physical ACT-Sort. Binary pipe transports only images, state and protocol headers."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np
from PIL import Image

from sim.g3_raw import require
from sim.g3_split import digest, read_json, write_json

PROTOCOL = "sort-v1"
PIXELS = 2 * 256 * 256 * 3
BODY = PIXELS + 9*4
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
            all(x.any() for x in rgb) and q.shape == (9,) and q[-2:].tolist() in ([1,0],[0,1]) and np.isfinite(q).all(), "Invalid observation")
    return rgb.tobytes()+q.tobytes()


def worker(checkpoint, nonce):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from sim.g6_policy import predict, STATE, VIEWS, CONFIG
    from sim.g6_train import selected, initialize
    stream = sys.stdout.buffer
    sys.stdout = sys.stderr
    def audit(event,args):
        if event != "open" or not isinstance(args[0], (str,bytes)):
            return
        filename = Path(os.fsdecode(args[0]))
        if (filename.name in ("schedule.json","placements.json","test-reservation.json","initial.json")
                or filename.suffix in (".jsonl",".parquet",".zip")
                or filename.stem in ("expert","expert_evaluation","env","g6_eval","robot")
                or "raw" in filename.parts):
            raise PermissionError("Policy file boundary: "+str(filename))
    sys.addaudithook(audit)
    initialize()
    model, processor, marker = selected(checkpoint, "cuda")
    handshake = dict(action_stats=[processor.stats["action"][k].tolist() for k in ("mean","std")],protocol=PROTOCOL, nonce=nonce, sha=marker["sha256"], config=digest(CONFIG))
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
            require(h["step"] > 0 and h["reset"], "Unreset episode")
            episode = h["episode"]
            step = -1
        require(h["step"] > step and h["step"] % 25 == 0, "Stale request")
        step = h["step"]
        if h["reset"]:
            model.reset()
        frames = np.frombuffer(body[:PIXELS], np.uint8).reshape(2, 256, 256, 3)
        state = torch.from_numpy(np.frombuffer(body[PIXELS:], "<f4").copy()).reshape(1,9)
        obs = {k:torch.from_numpy(f.copy()).permute(2,0,1).contiguous()[None].float()/255
               for k,f in zip(VIEWS,frames)}
        obs[STATE] = state
        z = predict(model, {k:v.cuda() for k,v in processor.manual(obs).items()}).cpu()
        y = processor.undo(z)
        stream.write(packet(dict(request=h, prediction=z.tolist(), actions=y.tolist())))
        stream.flush()


def action_stats(h):
    values=np.asarray(h["action_stats"],dtype="<f4")
    require(values.shape==(2,7) and hashlib.sha256(values.tobytes()).hexdigest()==
            "af67cbdb830a740c2ece129673950b3e9b336d8ffbaabbf0c3c9a09b805f73f1","C train stats")
    return values


def inverse(msg,h):
    mean,std=action_stats(h)
    raw=np.asarray(msg["prediction"],dtype=np.float32)
    require(np.array_equal(raw*std+mean,msg["actions"]),"Reverse normalization")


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
        try:
            self.p = subprocess.Popen([str(python), "-B", "-u", "-m", "sim.g6_rollout",
                                   str(checkpoint), self.nonce], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.stderr)
        except Exception:
            self.pool.shutdown()
            self.stderr.close()
            raise
        try:
            h, body = self.pool.submit(receive,self.p.stdout).result(120)
            action_stats(h)
            require(not body and h==dict(action_stats=h["action_stats"],protocol=PROTOCOL,nonce=self.nonce,sha=digest(checkpoint),
                                           config=digest(ROOT/"configs/g6.json")), "Handshake mismatch")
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
            inverse(msg,self.handshake)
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


from sim.g5_rollout import measured, physical, native, emit, allowed, failure, save_frames


def condition(state,goal):
    require(type(goal) is int and goal in (0,1),"Sort goal")
    return np.r_[state,1-goal,goal]


def advance(stable,velocity,error,gap,count):
    stable=stable+1 if velocity<=.03 and error<=.02 and gap>.045 else 0
    return stable,("SORT_ENDED" if stable>=10 else "TIMEOUT" if count>=360 else "RUNNING")


from sim.g6_io import atomic


def episode(env, client, folder, assignment, run_id, first):
    from sim.robot import step
    token = uuid4().hex
    m,d=env.m,env.d
    stable=count=0
    queue=deque()
    reset=True
    goal=assignment["goal"]
    common=dict(run=run_id,episode=env.episode,attempt=folder.name,seed=assignment["seed"],
                policy_mode="ACT",decision_id=None,B="NOT_CALLED",goal=goal,case=assignment["case"],
                source="REPLAY", checkpoint=client.handshake["sha"])
    write_json(folder/"context.json",dict(**common,token=token,assignment=assignment,handshake=client.handshake,
                                          initial=d.qpos.tolist(),joint_limits=m.jnt_range[:6].tolist()))
    start=time.perf_counter()
    status="RUNNING"
    reason=None
    latest=None
    try:
        while status=="RUNNING":
            position="observe"
            frames=first if not count else env.images()
            fid=f"{env.episode}_{env.tick}"
            state=measured(env)
            latest=dict(**common,frame_id=fid,step=env.tick,sim_time=d.time,phase="sort",
                        q=state[:6],gap=state[6],ctrl=d.ctrl.copy(),qvel=d.qvel[:6].copy(),
                        capture_id=None,chunk=None,action_id=None)
            position="images"
            latest["images"]=save_frames(folder,frames,fid)
            if not count:
                require(all(latest["images"][k]["sha256"]==assignment["images"][k]["sha256"]
                            for k in ("work","inspect")), "Initial camera identity")
            position="query"
            require(client.p.poll() is None, "ACT disconnected")
            if not queue:
                reply=client.query(token,env.tick,frames,condition(state,goal),reset)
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
                            require((d.qpos[:6]>=m.jnt_range[:6,0]).all() and (d.qpos[:6]<=m.jnt_range[:6,1]).all() and np.isfinite(d.qvel).all(),"Joint safety")
            finally:
                for row in ticks:
                    row["action_id"]=latest["action_id"]
                with (folder/"physics.jsonl").open("a",encoding="utf8") as stream:
                    for row in ticks:
                        print(json.dumps(row,default=native,allow_nan=False,separators=(",",":")),file=stream)
                latest.update(applied=len(ticks),after_step=env.tick,after_time=d.time,
                              after_q=measured(env),after_ctrl=d.ctrl.copy())
            position="transition"
            count+=1
            velocity=float(np.max(np.abs(d.qvel[:6])))
            error=float(np.max(np.abs(d.qpos[:6]-y[:6])))
            stable,status=advance(stable,velocity,error,float(measured(env)[6]),count)
            latest.update(stable=stable,velocity=velocity,error=error,discarded=len(queue) if status!="RUNNING" else 0,status=status)
            position="cycle"
            emit(folder/"cycles.jsonl",latest)
    except Exception as exc:
        status="SYSTEM_ERROR"
        reason=repr(exc)
        failure_row=failure(exc,**common,exception=type(exc).__name__,message=str(exc),position=position,step=env.tick,sim_time=d.time,
                            phase="sort",latest=latest,error=reason,discarded=len(queue),
                            status="DISCONNECTED" if client.p.poll() is not None else "ERROR")
        emit(folder/"error.jsonl",failure_row)
    finally:
        queue.clear()
        np.savez(folder/"end.npz",qpos=d.qpos,qvel=d.qvel,act=d.act,ctrl=d.ctrl,time=d.time,
                 qacc_warmstart=d.qacc_warmstart,qfrc_applied=d.qfrc_applied)
    result=dict(**common,step=env.tick,sim_time=d.time,status=status,reason=reason,phase="sort",
                seconds=time.perf_counter()-start)
    if status=="SYSTEM_ERROR":
        result["error_sha"]=failure_row["record_sha"]
    atomic(folder/"end.json",result)
    return result


def rollout(args):
    import msvcrt
    # A second simulator cannot own the generated XML in this worktree.
    with (ROOT/"artifacts/g1/generated/g6.lock").open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run_schedule(args)
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


_schedule_root=ROOT/'artifacts/G6/i01/start2'


def initial_views(row):
    frames=[]
    for name in ('work','inspect'):
        item=row['images'][name]
        path=_schedule_root/row['case']/item['path']
        require(digest(path)==item['sha256'],'initial image')
        frames.append(np.asarray(Image.open(path)))
    return frames


def schedule(p):
    global _schedule_root
    require(digest(p)=="c3edc55ec577ba7c3eb30c5800d9bc96ef599e2219b0d25d7b43ebadf7fb79ac","Unapproved schedule")
    _schedule_root=p.parent
    return read_json(p)


def model_id(path):
    return digest(path) if path.is_file() else None


def run_schedule(args):
    from sim.g6_start import restore
    from sim.g6_eval import recover, closure, stream_state, pending, registration, binding, verify_run
    rows=schedule(args.schedule)
    run=args.out
    run.mkdir(exist_ok=True)
    if not (run/'plan.json').exists():
        require({p.name for p in run.iterdir()}<={'plan.tmp'},'missing plan')
        run_id=uuid4().hex
        if (run/'plan.tmp').exists():
            import re
            match=re.search(rb'"run": "([a-f0-9]{0,32})',(run/'plan.tmp').read_bytes())
            if match:
                prefix=match[1].decode()
                run_id=prefix+run_id[len(prefix):]
                from sim.g6_eval import issued
                require(issued(run_id),'plan uuid')
        atomic(run/'plan.json',dict(run=run_id,checkpoint=model_id(args.checkpoint),
                                     schedule=digest(args.schedule),cases=[r['case'] for r in rows]))
    stream=stream_state()
    plan=read_json(run/"plan.json")
    require(plan["cases"]==[r["case"] for r in rows],"Changed cases")
    require(plan["checkpoint"]==model_id(args.checkpoint) and plan["schedule"]==digest(args.schedule),"Run changed")
    binding(run,plan)
    client=None
    try:
        if (run/"closed.json").exists():
            verify_run(run,rows,plan["checkpoint"])
            raise FileExistsError("Run already closed")
        for row in rows:
            case=row["case"]
            if recover(run,row,plan,stream):
                continue
            folder=next((p for p in run.glob(case+'_*') if pending(p,registration(p,plan,case))),None)
            if folder is None:
                folder=run/(case+"_"+uuid4().hex)
                folder.mkdir()
            common=registration(folder,plan,case)
            begin=folder/'begin.json'
            if begin.exists():
                raw=(json.dumps(common,indent=2,sort_keys=True)+'\n').replace('\n',os.linesep).encode()
                with begin.open('ab') as f:
                    f.write(raw[f.tell():])
                    f.flush()
                    os.fsync(f.fileno())
            else:
                atomic(begin,common)
            atomic(folder/"previous.json",{f.parent.name:digest(f) for f in run.glob(case+"_*/interrupted.json")})
            env=None
            try:
                position="startup"
                if plan['checkpoint'] is None:
                    raise FileNotFoundError(str(args.checkpoint))
                if not client:
                    client=Client(args.python_ml,args.checkpoint,folder)
                position="restore"
                env,state=restore(row,folder)
                require(state==row["start"],"Restored integration state")
                rendered=env.images()
                independent=save_frames(folder,rendered,"render")
                first=[]
                for k in ("work","inspect"):
                    v=row["images"][k]
                    path=args.schedule.parent/case/v["path"]
                    require(digest(path)==v["sha256"],"First RGB")
                    first.append(np.asarray(Image.open(path)))
                p=physical(env,None,None)
                initial={k:p[k].tolist() for k in ("pads","qpos","flange","part")}
                write_json(folder/"restore.json",dict(state=state,initial=initial,images=independent,
                    differences=[int(np.count_nonzero(x!=y)) for x,y in zip(rendered,first)]))
            except Exception as exc:
                emit(folder/"startup.jsonl",failure(exc,**common,exception=type(exc).__name__,message=str(exc),position=position,applied=0,python=str(args.python_ml),model=str(args.checkpoint),
                     step=env.tick if env else None,sim_time=env.d.time if env else None))
                result=dict(**common,status="SYSTEM_ERROR",reason=repr(exc),step=env.tick if env else None)
                atomic(folder/"end.json",result)
            else:
                result=episode(env,client,folder,row,plan["run"],first)
            finally:
                if env:
                    env.close()
            # Previous interruptions were already checked. Rebuild this case in order.
            from sim.g6_eval import validate
            score,receipt=validate(folder,row,plan,stream)
            require(score["status"]!="INTERRUPTED","uncommitted episode")
            atomic(folder/"receipt.json",receipt)
            atomic(folder/"score.json",dict(**score,receipt=digest(folder/"receipt.json")))
            print(case,result["status"],result["step"],result["reason"],flush=True)
            if result["status"]=="SYSTEM_ERROR":
                if client:
                    client.close(True)
                    client=None
                raise RuntimeError(result["reason"])
        atomic(run/"closed.json",closure(run,plan))
    finally:
        if client:
            client.close()


if __name__=="__main__":
    worker(Path(sys.argv[1]),sys.argv[2])
