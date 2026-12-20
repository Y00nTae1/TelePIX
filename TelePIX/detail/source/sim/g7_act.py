"""Use G5/G6 selection offline only. Online workers load the pinned winner without Val."""
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np

from sim import g5_rollout as scan, g6_rollout as sort
from sim.g7_inputs import MODELS, SHAS, pin
from sim.g3_raw import require
from sim.g3_split import digest
from sim.g7_store import uid,sha,exact


def modules(side):
    if side=="A":
        from sim import g5_policy as policy, g5_train as train
        return scan,policy,train
    require(side=="C","side")
    from sim import g6_policy as policy, g6_train as train
    return sort,policy,train


def offline():
    import torch
    for side in ("A","C"):
        _,_,train=modules(side)
        train.initialize()
        model,processor,marker=train.selected(MODELS[side].absolute(),"cuda")
        require(marker["sha256"]==SHAS[side],"selection")
        print(side,marker,torch.cuda.get_device_name(),torch.__version__,train.revision(),flush=True)
        del model,processor


def worker(side,nonce):
    import torch
    mod,policy,train=modules(side)
    out=sys.stdout.buffer
    sys.stdout=sys.stderr

    def guard(event,args):
        if event=="open" and isinstance(args[0],(str,bytes)):
            p=Path(os.fsdecode(args[0]))
            if p.suffix in (".db",".npz",".parquet",".zip",".jsonl") or "raw" in p.parts or p.name=="schedule.json":
                raise PermissionError(str(p))
    sys.addaudithook(guard)
    train.initialize()
    path=MODELS[side].absolute()
    data,marker=train.read_state(path)
    exp=data["experiment"]
    require(marker["sha256"]==SHAS[side] and exp["TEST_ONLY"] is False and exp["settings"]==train.settings(),"pinned winner")
    model=train.validate(data,exp).cuda().eval()
    require(all(torch.isfinite(v).all() for v in model.state_dict().values()),"model finite")
    proc=train.Processor(exp["stats"],"cpu")
    h=dict(protocol=mod.PROTOCOL,nonce=nonce,sha=marker["sha256"],config=digest(policy.CONFIG))
    if side=="C":
        h["action_stats"]=[proc.stats["action"][k].tolist() for k in ("mean","std")]
    out.write(mod.packet(h))
    out.flush()
    count=0
    episode=None
    while True:
        try:
            req,body=mod.receive(sys.stdin.buffer)
        except EOFError:
            break
        count+=1
        require(req["nonce"]==nonce and req["seq"]==count and len(body)==mod.BODY and req["hash"]==sha(body),"request")
        if episode!=req["episode"]:
            require(req["reset"] and ((req["step"]==0) if side=="A" else req["step"]>0),"reset")
            episode=req["episode"]
            tick=-1
        require(req["step"]>tick and req["step"]%25==0,"tick")
        tick=req["step"]
        if req["reset"]:
            model.reset()
        frames=np.frombuffer(body[:mod.PIXELS],np.uint8).reshape(2,256,256,3)
        q=np.frombuffer(body[mod.PIXELS:],"<f4").copy()
        require(mod.encode(frames,q)==body,"observation")
        obs={k:torch.from_numpy(f.copy()).permute(2,0,1).contiguous()[None].float()/255
             for k,f in zip(policy.VIEWS,frames)}
        obs[policy.STATE]=torch.from_numpy(q)[None]
        z=policy.predict(model,{k:v.cuda() for k,v in proc.manual(obs).items()}).cpu()
        out.write(mod.packet(dict(request=req,prediction=z.tolist(),actions=proc.undo(z).tolist())))
        out.flush()


class Client(scan.Client):
    def __init__(self,python,model,folder):
        self.side="A" if model==MODELS["A"] else "C"
        self.nonce=uid()
        self.count=0
        self.pool=ThreadPoolExecutor(1)
        self.stderr=(folder/(self.nonce+".err")).open("xb")
        try:
            self.p=subprocess.Popen([str(python),"-B","-u","-m","sim.g7_act",self.side,self.nonce],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr)
            h,body=self.pool.submit(scan.receive,self.p.stdout).result(120)
            require(not body and h["nonce"]==self.nonce and h["sha"]==SHAS[self.side],"worker")
            self.handshake=h
        except BaseException:
            if hasattr(self,"p"):
                self.close(True)
            else:
                self.pool.shutdown()
                self.stderr.close()
            raise

    def query(self,*args):
        return (scan if self.side=="A" else sort).Client.query(self,*args)


if __name__=="__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    if sys.argv[1:]==["offline"]:
        offline()
    else:
        worker(*sys.argv[1:])
