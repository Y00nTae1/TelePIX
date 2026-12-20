"""TEST_ONLY. Prefix and publication controls for the frozen Val traces."""
import copy
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(os.getenv("G8_VAL","artifacts/G8/i03"))
if importlib.util.find_spec("mujoco"):
    from sim import g8_metrics as g


@unittest.skipUnless(importlib.util.find_spec("mujoco") and (ROOT/"complete.json").exists(),"R2 measured Val")
class Measured(unittest.TestCase):
    def test_ticks(self):
        registration=g.checked(ROOT)
        report=g.read(ROOT/"attempts.json")
        key=report["attempts"][23]["attempt"]
        j=g.Journal(ROOT/"stream",readonly=True)
        self.addCleanup(j.close)
        with tempfile.TemporaryDirectory() as td:
            projection=g.ValProjection(Path(td))
            for raw,w,v in j.db.execute("SELECT raw,work,inspect FROM events ORDER BY id"):
                r=json.loads(raw)
                if r["attempt"]!=key or r["kind"]=="begin":
                    continue
                projection(r,[w,v])
                if r["kind"]=="transition" and r["value"]["step"]==1550:
                    break
            original=projection.by_id[key]
            for n,transition in [(t,False) for t in [*range(26),1535,1536,1550]]+[(1550,True)]:
                # Isolate the physical scorer. Slices inside one DB event are not persisted prefixes.
                d=dict(original,ticks=original["ticks"][:n])
                complete=1550 if transition else max(0,(n-1)//25)*25
                d["last"]=dict(row=None,stage="A",phase="approach" if n>1000 else "settle",tick=n)
                score={"ticks":complete,"collision":1536 if complete>=1536 else None}
                entry=dict(case="VAL23",attempt=key,A=score,C=None,e2e=False,
                           summary=dict(status="INTERRUPTED",ticks=n,pending="transition"))
                hist=g.chronology(d,entry,registration["schedule"]["VAL23"],td)
                self.assertEqual(hist["observed"].get("collision"),1536 if n>=1536 else None)
                self.assertEqual(hist["pending_ticks"],n-complete)
                self.assertEqual(hist["last_A_tick"],n or None)
                self.assertEqual(hist["first"][0]["kind"],"collision" if n>=1536 else "INTERRUPTED")
                print("TEST_ONLY physics slice",n,complete,hist["first"][0]["kind"])
        h=g.History(ROOT/"stream",registration)
        retry=copy.deepcopy(report["attempts"][0])
        retry.update(e2e=True,attempt="TEST_ONLY_recovery")
        self.assertEqual(g.aggregate(h,[*report["attempts"],retry])["rates"],report["rates"])

    def test_chronology(self):
        a=g.read(ROOT/"episodes.json")["ACT"]
        self.assertEqual(sum(e["first_failure"]=="collision" for e in a),5)
        self.assertEqual(sum(e["first_failure"]=="approach/TIMEOUT" for e in a),2)
        self.assertEqual(sum(e["first_failure"]=="settle/TIMEOUT" for e in a),43)
        for row in a:
            h=row["history"]
            self.assertEqual(h["events"][-1]["kind"],"TIMEOUT")
            self.assertEqual(h["events"][-1]["tick"],h["terminal"]["ticks"])

    def test_commit(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            expected=root/"source"
            dest=root/"output"
            expected.mkdir()
            for name in g.read(ROOT/"complete.json"):
                p=expected/name
                p.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/name,p)
            shutil.copytree(expected,dest)
            shutil.copyfile(ROOT/"complete.json",dest/"complete.json")
            g._commit(dest,expected)
            for field in ("camera","swap","tick","case","attempt","folder","face","rate","failure","max_diff","d","image","html","protocol"):
                name="episodes.json"
                if field=="d":
                    name="attempts.json"
                if field=="max_diff":
                    name="summary.json"
                if field in ("camera","image"):
                    name=next(n for n in g.read(ROOT/"complete.json") if n.startswith("replay/") and n.endswith(".png"))
                if field=="html":
                    name="replay/VAL00.html"
                if field=="protocol":
                    name="verified/protocol.json"
                p=dest/name
                if field=="camera":
                    with g.Image.open(p) as pic:
                        changed=pic.copy()
                        changed.paste(pic.crop((382,100,638,356)),(44,100))
                        changed.paste(pic.crop((44,100,300,356)),(382,100))
                        changed.save(p)
                elif field in ("image","html"):
                    p.write_bytes(p.read_bytes()+b"TEST_ONLY")
                else:
                    data=g.read(p)
                    if field=="d":
                        data["rates"]["e2e"]["d"]-=1
                    elif field=="max_diff":
                        data[field]["angle"]+=1
                    elif field=="protocol":
                        data["seeds"].reverse()
                    else:
                        e=data["EXPERT"][0]
                        a,b=e["faces"]
                        if field=="swap":
                            a["id"],b["id"]=b["id"],a["id"]
                        elif field in ("tick","face","rate"):
                            a[field]+=1
                        elif field=="failure":
                            data["ACT"][0]["first_failure"]=None
                        elif field=="attempt":
                            data["ACT"][0][field]=data["ACT"][1][field]
                        else:
                            e[field]=data["EXPERT"][1][field]
                    p.write_text(g.canonical(data))
                for refresh in (False,True):
                    if refresh:
                        rec=g.read(dest/"measured.json")
                        if name in rec:
                            rec[name]=g.digest(p)
                        (dest/"measured.json").write_text(g.canonical(rec))
                        marker=g.read(dest/"complete.json")
                        marker[name]=g.digest(p)
                        marker["measured.json"]=g.digest(dest/"measured.json")
                        (dest/"complete.json").write_text(g.canonical(marker))
                    with self.assertRaises(ValueError):
                        g._commit(dest,expected)
                    print("TEST_ONLY rejected",field,refresh)
                for f in (name,"measured.json","complete.json"):
                    shutil.copyfile(ROOT/f,dest/f)
            other=root/"interrupted"
            other.mkdir()
            (other/"replay").mkdir()
            with self.assertRaises(ValueError):
                g._commit(other,expected)
            for entry in (g.graph,g.freeze_protocol,lambda out:g.replay(out,"VAL00")):
                with self.assertRaisesRegex(ValueError,"partial publication"):
                    entry(other)
            target=root/"last_write"
            target.mkdir()
            stage=root/"stage"
            shutil.copytree(expected,stage)
            with patch.object(g,"write",side_effect=OSError("TEST_ONLY")):
                with self.assertRaises(OSError):
                    g._commit(target,stage)
            self.assertFalse((target/"complete.json").exists())
            for entry in (g.graph,g.freeze_protocol,lambda out:g.replay(out,"VAL00")):
                with self.assertRaisesRegex(ValueError,"partial publication"):
                    entry(target)
            with self.assertRaises(ValueError):
                g._commit(target,expected)
