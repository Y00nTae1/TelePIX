"""TEST_ONLY controller and malformed protocol checks, no scripted control policy."""
import io
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sim.g5_rollout import (Client, packet, receive, checked, encode, Transition, PHASES,
                            MINIMUM)


class Phases(unittest.TestCase):
    def test_exact_last_tick(self):
        for index, name in enumerate(PHASES):
            phase = Transition()
            phase.index, phase.phase = index, name
            limit = 20*phase.limits[name]
            for i in range(limit-1):
                phase.advance(.031 if i<limit-5 else .03, .02, .035)
                self.assertEqual(phase.phase,name)
            event = phase.advance(.03,.02,.045)
            self.assertEqual(event["count"],limit)
            self.assertEqual(phase.phase,(PHASES+("SCAN_ENDED",))[index+1])
            phase = Transition()
            phase.index, phase.phase = index, name
            for _ in range(limit):
                phase.advance(.031,.02,.04)
            self.assertEqual(phase.phase,"TIMEOUT")

    def test_minima_loss_and_transition(self):
        phase = Transition()
        for name,n in zip(PHASES,MINIMUM):
            for i in range(n):
                self.assertEqual(phase.phase,name)
                phase.advance(0,0,.04)
            self.assertNotEqual(phase.phase,name)
        self.assertEqual(phase.phase,"SCAN_ENDED")
        phase = Transition()
        phase.index,phase.phase = 3,"transport"
        for _ in range(4):
            phase.advance(0,0,.034)
            self.assertEqual(phase.phase,"transport")
        phase.advance(0,0,.046)
        self.assertEqual(phase.phase,"LOST")


class Protocol(unittest.TestCase):
    def test_stale(self):
        h = dict(step=0,seq=1,episode="ep",nonce="n",hash="h")
        for k in h:
            with self.assertRaises(ValueError):
                checked(({"request":{**h,k:"other"}},b""), h)
        with self.assertRaises(EOFError):
            receive(io.BytesIO(b""))
        for raw in (b"?",packet(h)[:-1],packet(h,b"x")):
            with self.assertRaises(ValueError):
                receive(io.BytesIO(raw))
        with self.assertRaises(ValueError):
            encode([],np.zeros(7))
        for invalid in ([], [[[float("nan")]*7]*20], [[[0.]*6]*20]):
            with self.assertRaises(ValueError):
                checked((dict(request=h,actions=invalid,prediction=invalid),b""), h)

    def test_unresponsive_and_disconnect(self):
        # Real two-view frames for transport only. Peer emits no action.
        import os
        if not os.environ.get("G5_TEST_IMAGES"):
            self.skipTest("Run with actual G5_TEST_IMAGES for peer fault injection")
        from PIL import Image
        images=np.load(os.environ["G5_TEST_IMAGES"],allow_pickle=False)
        with tempfile.TemporaryDirectory() as tmp:
            for i,action in enumerate(("time.sleep(30)","sys.exit(1)","sys.stdout.buffer.write(b'bad')")):
                client=Client.__new__(Client)
                client.count=0
                client.nonce="TEST_ONLY"
                client.pool=ThreadPoolExecutor(1)
                client.stderr=(Path(tmp)/f"{i}.err").open("xb")
                client.p=subprocess.Popen([sys.executable,"-B","-c",
                    "import sys,time,struct; n,m=struct.unpack('!II',sys.stdin.buffer.read(8)); "
                    "sys.stdin.buffer.read(n+m); "+action],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=client.stderr)
                with self.assertRaises((TimeoutError,EOFError,ValueError)):
                    client.query("token",0,images["rgb"],images["state"],True)
                self.assertIsNotNone(client.p.poll())
                self.assertTrue(client.stderr.closed)
                print("TEST_ONLY",i,client.p.pid,client.p.returncode,flush=True)



@unittest.skipUnless(importlib.util.find_spec("mujoco"), "G5 evaluator tests run in the simulator environment")
class Evidence(unittest.TestCase):
    def test_exception_literals(self):
        from sim.g5_eval import exception_matches
        from sim.g5_rollout import failure
        for exc in [RuntimeError(), RuntimeError(''), RuntimeError("한글 'test'\nC:\\경로\n"),
                    ValueError('one', 2), KeyError("name")]:
            try:
                try:
                    raise RuntimeError("prior")
                except RuntimeError as prior:
                    raise exc from prior
            except Exception as caught:
                row=failure(caught)
            self.assertTrue(exception_matches(row["reason"],row["traceback"]))
            self.assertFalse(exception_matches("RuntimeError('prior')",row["traceback"]))
            self.assertFalse(exception_matches(row["reason"],row["traceback"]+"extra\n"))
            self.assertFalse(exception_matches("exec('bad')",row["traceback"]))

    def test_writer_types(self):
        from sim.g5_eval import number, issued
        from uuid import uuid4
        self.assertTrue(number(0.0))
        for value in [False, 0, float("nan"), float("inf")]:
            self.assertFalse(number(value))
        uid=uuid4().hex
        self.assertTrue(issued(uid))
        for value in [None, uid.upper(), uid[:12]+"1"+uid[13:], uid[:16]+"0"+uid[17:]]:
            self.assertFalse(issued(value))
