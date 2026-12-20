"""TEST_ONLY storage boundaries. Never launches a simulator or a policy."""
import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from sim.g6_eval import partial_end, pending, read_json, check_atomic


class Storage(unittest.TestCase):
    def test_registration(self):
        with tempfile.TemporaryDirectory() as name:
            f=Path(name)
            record=dict(run=uuid4().hex,attempt="P00G0_"+uuid4().hex,case="P00G0",checkpoint=None)
            self.assertTrue(pending(f,record))
            p=f/'begin.tmp'
            p.write_bytes(b'{"attempt": "P00G0_')
            self.assertTrue(pending(f,record))
            check_atomic(f/'begin.json',record,True)
            self.assertFalse(pending(f,record))
            p.touch()
            with self.assertRaises(ValueError):
                check_atomic(f/'begin.json',record,True)

    def test_end_seconds(self):
        event=dict(case='P00G0',step=9338,status='SYSTEM_ERROR')
        for seconds in [1e-5,0.123456,20.0]:
            data=(json.dumps(dict(**event,seconds=seconds),sort_keys=True)+'\n').encode()
            for n in range(len(data)+1):
                self.assertTrue(partial_end(data[:n],event,0))
            self.assertFalse(partial_end(data.replace(b'9338',b'9339'),event,0))
            self.assertFalse(partial_end(data,event,30))

    def test_conflicting_metadata(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)/'closed.json'
            for raw in [b'{"a":1,"a":1}',b'NaN',b'{"s":Infinity}']:
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    read_json(p)

    def test_commit_prefix(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)/'previous.json'
            value={"P00G0_"+uuid4().hex:"0"*64}
            p.with_suffix('.tmp').write_bytes(b'{"P00G0_')
            check_atomic(p,value,True)
            original=p.read_bytes()
            check_atomic(p,value,True)
            with self.assertRaises(ValueError):
                check_atomic(p,{},True)
            self.assertEqual(original,p.read_bytes())

    def test_history_append(self):
        from sim.g6_eval import atomic, inventory, legacy_marker
        with tempfile.TemporaryDirectory() as name:
            f=Path(name)
            begin={'attempt':uuid4().hex}
            atomic(f/'begin.json',begin)
            tmp=f/'previous.tmp'
            tmp.write_bytes(b'{')
            marker=f/'interrupted.json'
            atomic(marker,dict(**begin,status='INTERRUPTED',evidence=inventory(f)))
            sealed=marker.read_bytes()
            for prefix in (b'{',b'{}',b'{}\n'):
                tmp.write_bytes(prefix)
                legacy_marker(f,begin,{})
            for conflict in (b'',b'{X',b'{}\n!'):
                tmp.write_bytes(conflict)
                with self.assertRaises(ValueError):
                    legacy_marker(f,begin,{})
            tmp.write_bytes(b'{}')
            atomic(f/'previous.json',{})
            legacy_marker(f,begin,{})
            self.assertEqual(sealed,marker.read_bytes())
