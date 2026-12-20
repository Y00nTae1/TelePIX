"""EXP2/4 decision worker. The only sample inputs are RGB bytes and the slot mask."""
import os
import sys
import time
import numpy as np

from sim.g7_inputs import MODELS,SHAS
from sim.g7_store import exact,require,sha,uid
from sim.g5_rollout import packet,receive,Client


def worker(nonce):
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    from sim.g4_train import initialize,read_state
    from sim.g4_model import Decision
    from sim.g4_data import tensors
    import torch
    output=sys.stdout.buffer
    sys.stdout=sys.stderr
    initialize()
    data,marker=read_state(MODELS["B"])
    require(marker["sha256"]==SHAS["B"] and data["step"]==500 and data["threshold"]==.5,"selection")
    model=Decision(data["stats"])
    model.load_state_dict(data["model"],strict=True)
    require(all(torch.isfinite(v).all() for v in model.state_dict().values()),"weights")
    model.cuda().eval()
    h=dict(nonce=nonce,sha=SHAS["B"])
    seq=0
    while True:
        output.write(packet(h))
        output.flush()
        mask=sys.stdin.buffer.read(2)
        if not mask:
            return
        seq+=1
        raw=sys.stdin.buffer.read(2*256*256*3)
        pair=np.frombuffer(raw,np.uint8).reshape(2,256,256,3)
        px,keep=tensors([(pair,[True,True])],mask.decode(),"cuda")
        result,=model.predict(px,keep)
        h=dict(nonce=nonce,seq=seq,sha=sha(raw),mask=keep[0].tolist(),result=result)


class Inspector:
    def __init__(self,python,folder):
        import subprocess
        from concurrent.futures import ThreadPoolExecutor
        self.nonce=uid()
        self.count=0
        self.pool=ThreadPoolExecutor(1)
        self.stderr=(folder/(self.nonce+".err")).open("xb")
        try:
            self.p=subprocess.Popen([str(python),"-B","-u","-m","sim.g9_decision",self.nonce],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr)
            h,b=self.pool.submit(receive,self.p.stdout).result(120)
            require(not b,"handshake")
            exact(h,dict(nonce=self.nonce,sha=SHAS["B"]),"B")
        except BaseException:
            if hasattr(self,"p"):
                self.close(True)
            else:
                self.pool.shutdown()
                self.stderr.close()
            raise

    close=Client.close

    def ask(self,mask,pair):
        self.count+=1
        def call():
            self.p.stdin.write(mask.encode()+pair.tobytes())
            self.p.stdin.flush()
            return receive(self.p.stdout)
        t=time.perf_counter()
        h,b=self.pool.submit(call).result(10)
        require(not b,"response")
        return dict(**h,seconds=time.perf_counter()-t)


if __name__=="__main__":
    worker(sys.argv[1])
