import json, os
from sim.g3_raw import require
from sim.g5_rollout import native


def atomic(path,value):
    raw=(json.dumps(value,sort_keys=True,allow_nan=False,default=native)+'\n').encode()
    tmp=path.with_suffix('.tmp')
    if path.exists():
        require(not tmp.exists() and path.read_bytes()==raw,'commit conflict')
        return
    if tmp.exists():
        require(raw.startswith(tmp.read_bytes()),'conflicting partial')
    with tmp.open('ab') as f:
        f.write(raw[f.tell():])
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)


