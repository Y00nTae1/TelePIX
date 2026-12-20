"""Append-only event stream. SQLite rollback transactions define the durable boundary."""
import hashlib
import io
import json
import math
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from sim.g3_raw import require
from sim.g5_rollout import native
from sim.g7_inputs import rgb


def uid():
    return uuid.uuid4().hex


def issued(s):
    return isinstance(s,str) and len(s)==32 and uuid.UUID(s).hex==s and uuid.UUID(s).version==4


def canonical(value):
    return json.dumps(value,default=native,sort_keys=True,allow_nan=False,separators=(",",":"))


def exact(actual,expected,why):
    require(canonical(actual)==canonical(expected),why)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def png(image):
    b=io.BytesIO()
    Image.fromarray(image).save(b,format="PNG",compress_level=1)
    return b.getvalue()


@contextmanager
def owner():
    import msvcrt
    # The scene compiler also shares one generated file per working tree.
    path=Path("artifacts/G7/writer.lock")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        yield


class Journal:
    def __init__(self,root,create=False,readonly=False):
        path=root/"events.db"
        if create:
            root.mkdir(parents=True)
        self.db=sqlite3.connect(path.absolute().as_uri()+"?mode="+("ro" if readonly else "rwc" if create else "rw"),
                                uri=True,timeout=10)
        if create:
            self.db.execute("CREATE TABLE events(id INTEGER PRIMARY KEY, raw TEXT NOT NULL, work BLOB, inspect BLOB, hash TEXT NOT NULL)")
        self.seq,self.head,self.wall=0,"",0.

    def append(self,attempt,kind,value,frames=None):
        blobs=[png(x) for x in frames] if frames is not None else [None,None]
        now=time.time()
        require(now>=self.wall,"clock reversal")
        row=dict(id=self.seq+1,previous=self.head,attempt=attempt,kind=kind,wall=now,value=value,
                 images=[sha(b) for b in blobs] if frames is not None else None)
        raw=canonical(row)
        head=sha(raw.encode())
        with self.db:
            self.db.execute("INSERT INTO events VALUES(?,?,?,?,?)",(row["id"],raw,*blobs,head))
        self.seq,self.head,self.wall=row["id"],head,now
        return row

    def records(self,start=0):
        for i,raw,w,v,digest in self.db.execute("SELECT * FROM events WHERE id>? ORDER BY id",(start,)):
            row=json.loads(raw)
            require(canonical(row)==raw and sha(raw.encode())==digest and i==self.seq+1,"event integrity")
            require(type(row["wall"]) is float and math.isfinite(row["wall"]) and row["wall"]>=self.wall,"clock")
            exact(row,dict(id=i,previous=self.head,kind=row["kind"],attempt=row["attempt"],value=row["value"],
                           wall=row["wall"],images=None if w is v is None else [sha(w),sha(v)]),"chain")
            self.seq,self.head,self.wall=i,digest,row["wall"]
            yield row, None if w is None else [rgb(w),rgb(v)],(w,v)

    def close(self):
        self.db.close()
