"""TEST_ONLY control-free validation using real published records."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sim.g7_store import Journal

BASE=Path("artifacts/G7")


@unittest.skipUnless(importlib.util.find_spec("mujoco"),"sim")
class Boundaries(unittest.TestCase):
    def test_actions(self):
        from sim.g7_run import check_actions
        for side,name,i in (("A","i01-test",9),("C","i01-resume",5288)):
            j=Journal(BASE/name,readonly=True)
            try:
                raw=j.db.execute("select raw from events where id=?",(i,)).fetchone()[0]
                reply=json.loads(raw)["value"]["data"]
            finally:
                j.close()
            check_actions(reply,side)
            for key in ("prediction","actions"):
                for offset in (0,19):
                    for val in (True,1,"1",None,1e-16,20.,42.,float("nan"),float("inf")):
                        r=deepcopy(reply)
                        r[key][0][offset][0]=val
                        self.assertRaises(ValueError,check_actions,r,side)
            r=deepcopy(reply)
            r["actions"][0].pop()
            self.assertRaises(ValueError,check_actions,r,side)

    def test_state_errors(self):
        from sim.g7_session import Attempt,Reader,EndPrefix
        for name,n,failure in (("i01-test",3,"Environment"),("i01-test",3,"state"),
                               ("i01-resume",5271,"saved"),("i01-resume",5271,"restore")):
            for error in (RuntimeError,KeyboardInterrupt):
                with self.subTest(failure=failure,error=error), tempfile.TemporaryDirectory() as td:
                    src=Journal(BASE/name,readonly=True)
                    dst=Journal(Path(td)/"TEST_ONLY",True)
                    try:
                        def row(i):
                            return json.loads(src.db.execute("select raw from events where id=?",(i,)).fetchone()[0])
                        begin=row(n)["value"]
                        self.assertEqual(row(n)["kind"],"begin")
                        attempt=Attempt(dst,begin,BASE/name,{})
                        if name=="i01-test":
                            def load(side):
                                attempt.side=side
                                for idx in (4,5):
                                    r=row(idx)
                                    dst.append(begin["attempt"],r["kind"],r["value"])
                            attempt.load=load
                        with patch("sim.g7_run."+failure,side_effect=error("TEST_ONLY")):
                            if error is KeyboardInterrupt:
                                self.assertRaises(error,attempt.execute)
                            else:
                                summary=attempt.execute()
                                self.assertEqual(summary["status"],"SYSTEM_ERROR")
                        dst.seq,dst.wall,dst.head=0,0.,""
                        read=Attempt(dst,begin,BASE/name,{},Reader(dst))
                        with patch("sim.g7_run."+failure,side_effect=AssertionError("unexpected retry")) as retry:
                            if error is KeyboardInterrupt:
                                self.assertRaises(EndPrefix,read.execute)
                            else:
                                self.assertEqual(read.execute(),summary)
                            retry.assert_not_called()
                    finally:
                        src.close()
                        dst.close()
