"""Session-scoped, lossless G3 A inputs. No split or phase fields reach ACT."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from sim.g3_audit import normalize_for_processor
from sim.g3_dataset import ActDataset, load_policy
from sim.g3_raw import require
from sim.g3_split import digest, read_json, write_json
from sim.g4_data import approved_files, safe, identity, pin, fingerprint
from sim.g6_policy import VIEWS, STATE, TARGET, validate, Processor

N = {"train": 33200, "val": 8300}
SHAPES = {"rgb": (2, 3, 256, 256), STATE: (9,), "action": (20, 7), "action_is_pad": (20,)}
SCHEDULE = "c3edc55ec577ba7c3eb30c5800d9bc96ef599e2219b0d25d7b43ebadf7fb79ac"


def hashes(batch):
    return {k: hashlib.sha256(x.contiguous().cpu().numpy().data).hexdigest() for k, x in batch.items()}


def equal(left, right, where):
    require(left.keys() == right.keys(), where)
    for k, x in left.items():
        y = right[k]
        if x.dtype != y.dtype or not torch.equal(x, y):
            raise ValueError(f"{where} {k} at {(x!=y).nonzero()[0]}, "
                             f"max={(x.double()-y.double()).abs().max()}")


def linked(rows):
    remaining = 0
    previous = None
    for index in reversed(range(len(rows))):
        r = rows[index]
        require(r["phase"]=="sort" and r["frame_index"]==index%166 and r["episode_index"]==index//166 and r["remaining"]==166-index%166,"Wrong C boundary")
        key = (r["episode"], r["phase"])
        remaining = remaining + 1 if previous == key else 1
        require(r["index"] == index and r["remaining"] == remaining, f"Chunk boundary {index}")
        previous = key


class Sources(ExitStack):
    def __init__(self, root, cache=None, inputs=None):
        super().__init__()
        self.root = root.absolute()
        self.cache = cache.absolute() if cache else None
        self.inputs = inputs
        self.files = {}
        self.arrays = {}
        self.a = self.root / "exports/development/C"

    def lock(self, p, expected=None):
        require(p.resolve(strict=True) == p and p.stat().st_nlink == 1, f"Alias {p}")
        pin(self, p)
        version = list(identity(p))
        checksum = digest(p)
        if expected:
            require(checksum == expected, f"Changed bytes {p}")
        self.files[p] = dict(identity=version, sha256=checksum)
        return self.files[p]

    def __enter__(self):
        super().__enter__()
        try:
            self.open_source()
            return self
        except BaseException:
            self.close()
            raise

    def open_source(self):
        approved = approved_files()
        source = {}
        for name, row in approved.items():
            if name in ("plan-hashes.json", "placements.json", "exports/development/COMMITTED.json") or (
                    name.startswith("exports/development/C/")):
                source[name] = self.lock(safe(self.root, name, approved), row["sha256"])
        self.source = source
        self.stats = normalize_for_processor(self.a.parent, "main_train", "C")
        self.version = fingerprint({name: item["sha256"] for name, item in source.items()})
        if self.inputs:
            self.lock((self.inputs / "schedule.json").absolute(), SCHEDULE)
        if self.cache:
            require(self.cache.resolve() == self.cache and self.cache.is_relative_to(Path(__import__("os").environ["TELEPIX_CACHE_ROOT"]))
                    and not self.cache.is_relative_to(self.root), "Invalid cache location")

    def verify(self):
        for p, item in self.files.items():
            require(list(identity(p)) == item["identity"], f"Changed session {p}")

    def reference(self, split, subset=None):
        require(split in N, "Train/Val only")
        path = self.a / split
        with (path / "links.jsonl").open(encoding="utf8") as f:
            links = list(map(json.loads, f))
        linked(links)
        from sim.g3_dataset import state_vector
        approved=approved_files()
        raw=[]
        for link in links[::166]:
            def fetch(name):
                k=link["attempt"]+"/"+name+".jsonl"
                path=safe(self.root,k,approved)
                self.lock(path,approved[k]["sha256"])
                return list(map(json.loads,path.read_bytes().splitlines()))
            command,=fetch("command")
            obs,acts=[[r for r in fetch(k) if r["phase"]=="sort"] for k in ("observations","actions")]
            require(len(acts)==166 and len(obs)==167 and obs[-1]["step"]==acts[-1]["next_step"] and command["step"]==link["step"],"command")
            for o,a in zip(obs[:-1],acts,strict=True):
                r=links[len(raw)]
                require(r["step"]==o["step"]==a["step"] and r["action_id"]==a["action_id"] and r["frame_id"]==o["frame_id"]==a["frame_id"],"raw linkage")
                raw.append((state_vector(o,"C",command["goal"]),a["action"]))
        self.expected=np.stack([x[0] for x in raw]),np.array([x[1] for x in raw],np.float32)
        ds = ActDataset(load_policy(path, "C", split), links)
        require(len(ds) == N[split], "Wrong row count")
        return DataLoader(ds, batch_size=16, num_workers=0, sampler=subset)

    def path(self, split, key):
        return self.cache / f"{split}-{key}.npy"

    def load(self, receipt):
        require(receipt["source"] == self.source and receipt["path"] == str(self.cache)
                and receipt["counts"] == N and receipt["schedule"] == SCHEDULE, "Foreign cache")
        for split, n in N.items():
            for k, shape in SHAPES.items():
                p = self.path(split, k)
                require(self.lock(p) == receipt["cache"][p.name], f"Cache identity {p}")
                a = np.load(p, mmap_mode="r", allow_pickle=False)
                require(a.shape == (n, *shape) and a.dtype == dtype(k), "Cache layout")
                self.arrays[split, k] = a

    def batch(self, split, indices, device="cpu"):
        require(split in N and len(indices) and min(indices) >= 0 and max(indices) < N[split],
                "Invalid split/index")
        def take(k):
            return torch.from_numpy(self.arrays[split, k][indices]).to(device)
        rgb = take("rgb").float().div_(255)
        return {**{key: rgb[:, i].contiguous() for i, key in enumerate(VIEWS)},
                **{key: take(key) for key in (STATE, *TARGET)}}


def dtype(k):
    return {"rgb": np.uint8, "action_is_pad": np.bool_}.get(k, np.float32)


def build(src, out):
    start = time.perf_counter()
    src.cache.mkdir()
    processor = Processor(src.stats, "cpu")
    cache = {}
    for split, n in N.items():
        dest = {k: np.lib.format.open_memmap(src.path(split, k), mode="w+", dtype=dtype(k),
                                             shape=(n, *shape)) for k, shape in SHAPES.items()}
        count = 0
        with (out / f"{split}.jsonl").open("x") as f:
            for ref in src.reference(split):
                validate(ref, True)
                end = count + len(ref[STATE])
                indices=np.arange(count,end)
                pos=indices[:,None]+np.arange(20)
                last=(indices[:,None]//166+1)*166-1
                states,actions=src.expected
                equal(ref,{**ref,STATE:torch.from_numpy(states[indices]),"action":torch.from_numpy(actions[np.minimum(pos,last)]),"action_is_pad":torch.from_numpy(pos>last)},count)
                rgb = torch.stack([ref[k] for k in VIEWS], dim=1).mul_(255).round_().byte()
                dest["rgb"][count:end] = rgb.numpy()
                for k in (STATE, *TARGET):
                    dest[k][count:end] = ref[k].numpy()
                src.arrays.update({(split, k): v for k, v in dest.items()})
                fast = src.batch(split, np.arange(count, end))
                equal(ref, fast, (split, count))
                proc = processor.forward(ref)
                manual = processor.manual(fast)
                equal({k: proc[k] for k in ref}, manual, (split, count))
                torch.testing.assert_close(processor.inverse(proc["action"]), ref["action"], atol=1e-6, rtol=0)
                print(json.dumps(dict(start=count, end=end, raw=hashes(ref), normalized=hashes(manual),
                                      max_error=0)), file=f)
                count = end
                if count % 1600 == 0:
                    print(split, count, time.perf_counter() - start, flush=True)
        require(count == n, "Missing rows")
        src.arrays.clear()
        for k in SHAPES:
            dest.pop(k).flush()
            p = src.path(split, k)
            cache[p.name] = src.lock(p)
    src.verify()
    write_json(out / "receipt.json", dict(source=src.source, path=str(src.cache), counts=N,
                                          cache=cache, schedule=SCHEDULE, seconds=time.perf_counter()-start,
                                          manifest=src.version, decodes=2*sum(N.values()),
                                          disk_reads="NOT_MEASURED"))


def compare(src, out, policy, device):
    """Two forwards per batch with separately loaded observations and exact output checks."""
    from sim.g6_policy import OBS, predict
    clocks = {k: 0.0 for k in ("reference", "reuse", "forward_ref", "forward_fast")}
    proc = Processor(src.stats, "cpu")
    policy.eval()

    def now():
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def forward(batch):
        z = predict(policy, {k: batch[k].to(device) for k in OBS}).cpu()
        return {"normalized": z, "physical": proc.inverse(z)}

    for split, n in N.items():
        start = now()
        loader = iter(src.reference(split))
        with (out / f"{split}.jsonl").open("x") as f:
            for i in range(0, n, 16):
                ref = next(loader)
                end = min(i+16, n)
                a = proc.forward(ref)
                t = now()
                clocks["reference"] += t - start
                raw = src.batch(split, np.arange(i, end))
                b = proc.manual(raw)
                clocks["reuse"] += now() - t
                equal(ref, raw, ("raw", split, i))
                equal({k: a[k] for k in raw}, b, ("normalized", split, i))
                t = now()
                pred = forward(a)
                t2 = now()
                clocks["forward_ref"] += t2 - t
                alt = forward(b)
                clocks["forward_fast"] += now() - t2
                equal(pred, alt, ("predictions", split, i))
                equal({"inverse": alt["physical"]}, {"inverse": proc.undo(alt["normalized"])},
                      ("inverse", split, i))
                print(json.dumps(dict(start=i, end=end, normalized=hashes(b), results=hashes(pred),
                                      max_error=0)), file=f)
                if i % 1600 == 0:
                    print(split, i, clocks, flush=True)
                start = now()
            require(next(loader, None) is None, "Extra source rows")
    src.verify()
    write_json(out / "compare.json", dict(
        clock=clocks, counts=N, device=device, max_error=0, disk_reads="NOT_MEASURED",
        reference=dict(source_files=len(src.source), bytes=sum(r["identity"][2] for r in src.source.values()),
                       decodes=2 * sum(N.values())),
        reuse=dict(array_opens=len(src.arrays), bytes=sum(a.nbytes for a in src.arrays.values()), decodes=0)))

