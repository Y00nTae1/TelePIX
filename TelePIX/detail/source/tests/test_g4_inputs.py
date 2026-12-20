"""TEST_ONLY destructive probes are confined to fresh physical copies."""
from contextlib import ExitStack
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
from PIL import Image

from sim.g3_dataset import b_sample
from sim.g3_raw import require
from sim.g3_split import digest, write_json
from importlib.util import find_spec
if find_spec("torch"):
    from sim.g4_data import B, Sources, load_once, pin, safe
else:
    Sources = object


def probe(src, out):
    records = {}
    row = src.rows[src.ids["train"][0]]
    other = src.rows[src.ids["val"][0]]
    root = out / "TEST_ONLY"
    root.mkdir()

    def denial(name, fn, kinds=(ValueError, OSError)):
        try:
            fn()
        except kinds as exc:
            records[name] = {"error": type(exc).__name__, "detail": str(exc)}
            return
        raise AssertionError(f"Unexpected acceptance: {name}")

    for k in ("test-reserved", "../test", str(src.root / "placements.json"), "raw/../placements.json"):
        denial("path/" + k, lambda: safe(src.root, k, src.approved))
    for k in ("pilot-000-g1", "test", other["episode"], "../raw"):
        denial("id/" + k, lambda: src.sample(k))

    def clone(relative):
        p = root / relative
        p.parent.mkdir(exist_ok=True, parents=True)
        require(not p.exists(), "Output already exists")
        shutil.copyfile(src.root / relative, p)
        require(not p.samefile(src.root / relative) and p.stat().st_nlink == 1, "Expected new physical copy")
        return p

    # Prefix validation stops before reading substituted members or following untrusted paths.
    for name in ("plan-hashes.json", "config.json", "placements.json", "exports/development/COMMITTED.json",
                 B+"inputs.jsonl", B+"labels.jsonl", B+"diagnostics.jsonl", B+"g3-stats.json"):
        clone(name)
    marker = root / "exports/development/COMMITTED.json"
    original = marker.read_bytes()

    def modified(case, name, payload):
        p = root / name
        before = p.read_bytes()
        p.write_bytes(payload)
        for update in (False, True):
            if update:
                meta = json.loads(original)
                meta["files"][name.removeprefix("exports/development/")] = digest(p)
                marker.write_text(json.dumps(meta))
            with ExitStack() as stack:
                denial(case + ("_refreshed" if update else "_stale"),
                       lambda: stack.enter_context(Sources(root)), (ValueError,))
        marker.write_bytes(original)
        p.write_bytes(before)

    lines = (root / (B+"inputs.jsonl")).read_bytes().splitlines(True)
    for case in ("episode", "group", "face", "camera", "time", "leak", "mask", "absolute", "escape"):
        entry = json.loads(lines[0])
        slot = entry["slots"][0]
        if case in ("episode", "group"):
            entry[case] = other[case]
        elif case == "face":
            entry["slots"].reverse()
        elif case == "camera":
            slot["filename"] = slot["filename"].replace("_inspect", "_work")
        elif case == "time":
            slot["frame_id"] = entry["slots"][1]["frame_id"]
        elif case == "leak":
            entry["y"] = 0
        elif case == "mask":
            entry["mask"] = [1, 1]
        else:
            entry["attempt"] = str(root) if case == "absolute" else "../raw"
        modified(case, B+"inputs.jsonl", json.dumps(entry).encode()+b"\n"+b"".join(lines[1:]))
    labels = (root / (B+"labels.jsonl")).read_bytes()
    modified("label", B+"labels.jsonl", labels.replace(b'"y":0', b'"y":1', 1))
    stats = root / (B+"g3-stats.json")
    with ExitStack() as stack:
        pin(stack, stats)
        denial("replace_stats_locked", lambda: stats.write_bytes(b"{}"), (PermissionError,))
    modified("stats", B+"g3-stats.json", stats.read_bytes().replace(b"false", b"true ", 1))
    modified("diagnostics", B+"diagnostics.jsonl", b"{}\n")

    name = src.names[row["assignment"]]
    archive = clone(name)
    def actual(fast):
        return load_once(archive, row["slots"], Counter()) if fast else b_sample(root, row)
    def normal():
        for fast in (False, True):
            for a, b in zip(actual(fast), src.sample(row["assignment"]), strict=True):
                np.testing.assert_array_equal(a, b)
    normal()
    with SourcesForProbe(root, src.approved) as live:
        key = row["assignment"]
        live.rows = {key: row}
        live.names = {key: name}
        live.bindings = {key: src.bindings[key]}
        live.sizes = {key: src.sizes[key]}
        live.sample(key)
        require(live.counts["misses"] == 1, "Probe did not cache actual input")
        denial("hot_write", lambda: archive.open("r+b"), (PermissionError,))
        denial("hot_delete", archive.unlink, (PermissionError,))
        alt_hot = root / "substitute"
        alt_hot.write_bytes(b"TEST_ONLY")
        denial("hot_replace", lambda: os.replace(alt_hot, archive), (PermissionError,))
        live.sample(key)
        require(live.counts["hits"] == 1, "Probe did not reuse locked input")
        live.rows[key] = {**row, "attempt": "../test"}
        denial("hot_reference", lambda: live.sample(key))
    denial("expired", lambda: live.sample(key))
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.restype = ctypes.c_void_p
    handle = create(str(archive), 0x80000000, 0, None, 3, 0, None)
    require(handle != ctypes.c_void_p(-1).value, "Cannot acquire exclusive read probe")
    try:
        for fast in (False, True):
            denial(f"read_denied_{fast}", lambda: actual(fast), (PermissionError,))
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))
    alt = root / "replacement"
    alt.write_bytes(b"TEST_ONLY")
    with ExitStack() as stack:
        pin(stack, archive)
        for case, fn in (("delete", archive.unlink), ("replace", lambda: os.replace(alt, archive)),
                         ("write", lambda: archive.open("r+b"))):
            denial(case+"_locked", fn, (PermissionError,))
    alias_path = archive.with_name("alias.zip")
    os.link(archive, alias_path)
    denial("hardlink", lambda: safe(root, name, src.approved))
    alias_path.unlink()
    with archive.open("r+b") as f:
        f.seek(10)
        before = f.read(1)
        f.seek(10)
        f.write(bytes([before[0] ^ 1]))
    raw_marker = clone(row["attempt"] + "/COMMITTED.json")
    for update in (False, True):
        if update:
            meta = json.loads(raw_marker.read_bytes())
            meta["files"]["frames.zip"] = digest(archive)
            raw_marker.write_text(json.dumps(meta))
        for fast in (False, True):
            with SourcesForProbe(root, src.approved) as trial:
                trial.rows, trial.names = {key: row}, {key: name}
                trial.bindings = {key: src.bindings[key]}
                denial(f"length_preserved_fast={fast}_refresh={update}", lambda: trial.sample(key, fast))
    # Real captured bytes only, in a new local test archive.
    with ZipFile(src.root / name) as z:
        members = {s["filename"]: z.read(s["filename"]) for s in row["slots"]}
    for case in ("missing", "wrong_sha", "mode"):
        local = json.loads(json.dumps(row))
        with ZipFile(archive, "w") as z:
            for j, (key, data) in enumerate(members.items()):
                if not j:
                    if case == "missing":
                        continue
                    if case == "wrong_sha":
                        data = list(members.values())[1]
                    else:
                        buf = io.BytesIO()
                        with Image.open(io.BytesIO(data)) as image:
                            image.convert("L").save(buf, format="PNG")
                        data = buf.getvalue()
                        local["slots"][0]["sha256"] = hashlib.sha256(data).hexdigest()
                z.writestr(key, data)
        denial(case+"_base", lambda: b_sample(root, local), (KeyError, ValueError))
        denial(case+"_fast", lambda: load_once(archive, local["slots"], Counter()), (KeyError, ValueError))
    archive.rename(root / "invalid.zip")
    denial("absent", lambda: actual(True))
    clone(name)
    normal()
    write_json(out / "negative.json", dict(denials=records, clean_before_after=True))


class SourcesForProbe(Sources):
    def __init__(self, root, approved):
        super().__init__(root)
        self.approved = approved

    def start(self):
        # Exercise a single path's actual lock + hash check without a second dataset.
        self.active = True
