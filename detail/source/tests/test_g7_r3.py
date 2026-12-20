"""TEST_ONLY replay of the published LINK1 inputs. No policy or physics step."""
import importlib.util
from itertools import islice
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sim.g7_store import Journal

ROOT=Path("artifacts/G7/i01-resume")


def source():
    j=Journal(ROOT,readonly=True)
    try:
        j.seq=5270
        j.head=j.db.execute("select hash from events where id=5270").fetchone()[0]
        return list(islice(j.records(5270),20))
    finally:
        j.close()


def write(out,stage):
    import sim.g7_run as run
    rows=source()
    actor=run.Attempt(out,rows[0][0]["value"],ROOT,{})
    initial=out.seq
    event=actor.event
    state=run.state
    failures=[]

    def read(env):
        if actor.side=="C" and actor.next_event=="ready" and not failures:
            failures.append(stage)
            if stage=="read":
                raise OSError("sensor unavailable")
            if stage=="interrupt":
                raise KeyboardInterrupt
            if stage=="move":
                return dict(state(env),tick=0)
        return state(env)

    def recorded(name,meta=None,fn=None,pictures=False):
        if name not in ("error","snapshot","end"):
            row,frames,_=rows[out.seq-initial+1]
            assert row["kind"]==name
            if actor.side=="C" and stage==name:
                def fn():
                    raise RuntimeError("publication failed")
            elif name in ("ready","B_result","render"):
                fn=lambda:frames if pictures else row["value"]["data"]
        return event(name,meta,fn,pictures)

    actor.event=recorded
    with patch.object(run,"state",read):
        summary=actor.execute()
    assert len(failures)==int(stage!="ready")
    return summary


def replay(dst):
    from sim.g7_session import Reader,Attempt
    j=Journal(dst,readonly=True)
    reader=Reader(j)
    try:
        actor=Attempt(j,source()[0][0]["value"],ROOT,{},reader)
        summary=actor.execute()
        assert reader.peek() is None
        return summary
    finally:
        reader.events.close()
        j.close()


@unittest.skipUnless(importlib.util.find_spec("mujoco"),"sim")
class Handoff(unittest.TestCase):
    def test_boundaries(self):
        from sim.g7_run import EndPrefix
        for stage in ("ready","read","observe","move","interrupt"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as td:
                dst=Path(td)/stage
                out=Journal(dst,create=True)
                try:
                    if stage in ("move","interrupt"):
                        self.assertRaises(ValueError if stage=="move" else KeyboardInterrupt,write,out,stage)
                    else:
                        result=write(out,stage)
                        self.assertEqual(result["calls"],dict(A=0,B=1,C=0))
                        self.assertEqual((result["goal"],result["ticks"],result["status"]),(0,0,"SYSTEM_ERROR"))
                        print(stage,result)
                finally:
                    out.close()
                if stage in ("move","interrupt"):
                    self.assertRaises(ValueError if stage=="move" else EndPrefix,replay,dst)
                else:
                    self.assertEqual(replay(dst),result)
