"""Immutable episode sources for the G4 experiment. No global image cache."""
from collections import Counter
from contextlib import ExitStack
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import time
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from sim.g3_audit import expected_b
from sim.g3_dataset import b_sample
from sim.g3_raw import require, ledger
from sim.g3_split import digest, load_placements, read_json


HERE = Path(__file__).resolve().parents[1]
CONFIG = HERE / "configs/g4.json"
MANIFEST = HERE / "workflow/evidence/G3/manifest.json"
SOURCE = "artifacts/G3/run02/"
B = "exports/development/B/"
KEY = "observation.images.inspect"
MASKS = {"11": (True, True), "10": (True, False), "01": (False, True), "00": (False, False)}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def config(path=CONFIG):
    result = read_json(path)
    require(fingerprint(result) == "f5e14aa0f5a8aae80bdba044b623f4910b5cb3c80536bb5918b692bcb8da77b8",
            "Unapproved G4 configuration")
    return result


def approved_files():
    encoded = MANIFEST.read_bytes()
    require(hashlib.sha256(encoded).hexdigest() == config()["manifest_sha256"], "Wrong G3 manifest")
    return {e["path"][len(SOURCE):]: e for e in json.loads(encoded) if e["path"].startswith(SOURCE)}


def safe(root, name, approved):
    # Never resolve untrusted names or enumerate outside the approved dataset.
    require(name in approved and "test" not in name.lower().split("/")[0], "Not a development input")
    p = root / name
    require(p.resolve(strict=True) == p and p.is_relative_to(root)
            and p.is_file() and p.stat().st_nlink == 1, f"Noncanonical or shared input {p}")
    return p


def pin(stack, path):
    """Deny writers/deletion for this session. File IDs are also checked on access."""
    if os.name != "nt":
        raise OSError("G4 cache requires Windows read sharing")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel.CreateFileW
    handle.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                       ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    handle.restype = ctypes.c_void_p
    h = handle(str(path), 0x80000000, 1, None, 3, 0, None)
    if h == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    stack.callback(kernel.CloseHandle, ctypes.c_void_p(h))


def identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_nlink


def load_once(path, slots, counters):
    images = np.empty((2, 256, 256, 3), dtype=np.uint8)
    with ZipFile(path) as archive:
        counters["zip_opens"] += 1
        for i, slot in enumerate(slots):
            raw = archive.read(slot["filename"])
            counters["member_reads"] += 1
            counters["logical_bytes"] += len(raw)
            require(hashlib.sha256(raw).hexdigest() == slot["sha256"], "B capture RGB digest mismatch")
            with Image.open(io.BytesIO(raw)) as image:
                require(image.format == "PNG" and image.mode == "RGB" and image.size == (256, 256),
                        "Expected 256 x 256 PNG RGB")
                pixels = np.asarray(image)
                require(pixels.dtype == np.uint8 and pixels.shape == (256, 256, 3), "Invalid pixels")
                images[i] = pixels
                counters["decodes"] += 1
    return images, np.ones(2, dtype=bool)


def tensors(pairs, condition, device):
    require(condition in MASKS, "Unknown mask")
    images, availability = zip(*pairs, strict=True)
    pixels = torch.from_numpy(np.stack(images)).permute(0, 1, 4, 2, 3)
    mask = torch.from_numpy(np.stack(availability) & np.asarray(MASKS[condition]))
    return pixels.to(device=device, dtype=torch.float32), mask.to(device=device)


class Sources:
    def __init__(self, root, *, role="implementation"):
        self.root = Path(root).absolute()
        self.session = (role, uuid4().hex, str(self.root))
        self.cache = {}
        self.guards = {}
        self.counts = Counter()
        self.stack = ExitStack()
        self.active = False

    def __enter__(self):
        try:
            self.start()
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *_):
        self.active = False
        self.cache.clear()
        self.stack.close()

    def check(self, name):
        p = safe(self.root, name, self.approved)
        if name in self.guards:
            require(identity(p) == self.guards[name], f"Input identity changed {p}")
            with p.open("rb"):
                self.counts["read_probes"] += 1
        else:
            pin(self.stack, p)
            expected = self.approved[name]
            require(p.stat().st_size == expected["bytes"] and digest(p) == expected["sha256"],
                    f"G3 input mismatch {name}")
            self.guards[name] = identity(p)
            self.counts["verification_bytes"] += expected["bytes"]
        return p

    def start(self):
        start = time.perf_counter()
        require(not self.guards and self.root.resolve(strict=True) == self.root
                and self.root != HERE / SOURCE and ".." not in self.root.parts, "Use a fresh isolated G3 copy")
        self.approved = approved_files()
        for name in ("plan-hashes.json", "config.json", "placements.json", "exports/development/COMMITTED.json",
                     B+"inputs.jsonl", B+"labels.jsonl", B+"diagnostics.jsonl", B+"g3-stats.json"):
            self.check(name)
        folder = self.root / B
        records = ledger(folder, "inputs")
        specs = list(load_placements(self.root, "development"))
        labels = ledger(folder, "labels")
        require(not ledger(folder, "diagnostics") and len(records) == len(labels) == len(specs) == 250,
                "Invalid development roster")
        self.rows = {}
        self.ids = {"train": [], "val": []}
        self.names = {}
        self.sizes = {}
        self.bindings = {}
        self.labels = {}
        for record, spec, target in zip(records, specs, labels, strict=True):
            key = spec["id"]
            require(key == record["assignment"] == target["assignment"] and key not in self.rows
                    and spec["split"] in self.ids and type(target["y"]) is int
                    and target["y"] == int(spec["variant"] != 0), "B assignment mismatch")
            base = record["attempt"] + "/"
            archive = base + "frames.zip"
            # Authoritative paths are selected by the signed-off manifest, never by external arguments.
            require(base.startswith("raw/" + key + "/") and archive in self.approved, "Unapproved episode")
            with ZipFile(self.check(archive)) as z:
                self.sizes[key] = sum(z.getinfo(slot["filename"]).file_size for slot in record["slots"])
            for part in ("result.json", "COMMITTED.json", "captures.jsonl", "frame-hashes.json",
                         "actions.jsonl", "observations.jsonl", "optics.jsonl"):
                self.check(base + part)
            attempt = self.root / base
            result = read_json(attempt / "result.json")
            require(result["status"] == "DONE" and result["variant"] == spec["variant"]
                    and read_json(attempt / "COMMITTED.json")["summary"]["eligible"] is True
                    and record == expected_b(self.root, spec, attempt, result)
                    and all(x is True for x in record["mask"]), "Ineligible or invalid B capture")
            self.rows[key] = record
            self.ids[spec["split"]].append(key)
            self.names[key] = archive
            self.bindings[key] = fingerprint(record)
            self.labels[key] = target["y"]
        require(len({x["episode"] for x in records}) == len({x["group"] for x in records}) == 250
                and list(map(len, self.ids.values())) == [200, 50], "Split overlap or omission")
        stats = read_json(folder / "g3-stats.json")["main_train"]
        self.stats = stats["features"][KEY]
        require(stats["inputs_sha256"] == config()["inputs_sha256"] and self.stats["count"] == 26214400
                and self.stats["constant"] == [False]*3, "Wrong training statistics")
        self.version = dict(manifest=config()["manifest_sha256"], config=digest(CONFIG),
                            loader=digest(Path(__file__)), split=fingerprint(self.ids),
                            inputs=digest(folder / "inputs.jsonl"), labels=digest(folder / "labels.jsonl"),
                            stats=digest(folder / "g3-stats.json"), ledger=fingerprint(
                                {name: self.approved[name]["sha256"] for name in self.guards}))
        self.session += (fingerprint(self.version),)
        self.active = True
        self.verify_seconds = time.perf_counter() - start

    def sample(self, key, fast=True):
        require(self.active and key in self.rows, "Unknown assignment or expired cache")
        row = self.rows[key]
        name = self.names[key]
        require(fingerprint(row) == self.bindings[key] and name == row["attempt"] + "/frames.zip",
                "Changed episode reference")
        path = self.check(name)
        cache_key = (self.session, self.guards[name], fingerprint(row))
        if not fast:
            # Count successful reads using the actual G3 loader (two reads per slot).
            images, mask = b_sample(self.root, row)
            self.counts.update(zip_opens=1, member_reads=4, decodes=2, misses=1)
            self.counts["logical_bytes"] += 2 * self.member_sizes(key)
        elif cache_key in self.cache:
            self.counts["hits"] += 1
            images, mask = self.cache[cache_key]
        else:
            self.counts["misses"] += 1
            images, mask = load_once(path, row["slots"], self.counts)
            images.flags.writeable = mask.flags.writeable = False
            self.cache[cache_key] = images, mask
        return images.copy(), mask.copy()

    def batch(self, keys, condition, device, fast=True):
        return tensors([self.sample(k, fast) for k in keys], condition, device)

    def member_sizes(self, key):
        # Collected once during integrity verification, outside the timed path.
        return self.sizes[key]
