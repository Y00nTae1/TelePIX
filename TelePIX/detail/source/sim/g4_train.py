"""Deterministic single-device training for the two-view inspection experiment."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torchvision

from sim.g3_raw import require
from sim.g3_split import digest, read_json, write_json
from sim.g4_data import HERE, config, fingerprint
from sim.g4_model import Decision


KST = timezone(timedelta(hours=9))
CLOCK = time.perf_counter
SEED = 410041
BATCH = 8
PER_EPOCH = 25
END = 500
DEVICE = "cuda:0"


def stamp():
    return datetime.now(KST).isoformat(timespec="milliseconds")


def log(path, **row):
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def sync():
    torch.cuda.synchronize()
    return CLOCK()


def initialize():
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one CUDA device")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == config()["cublas"], "cuBLAS config mismatch")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def environment():
    code = {name: digest(HERE / "sim" / name) for name in ("g4_train.py", "g4_data.py", "g4_model.py")}
    return dict(torch=str(torch.__version__), python=sys.version, cuda=torch.version.cuda,
                torchvision=str(torchvision.__version__), numpy=str(np.__version__),
                device=torch.cuda.get_device_name(0), cudnn=torch.backends.cudnn.version(), code=code)


def bce(logit, label):
    require(type(logit) in (float, int) and math.isfinite(logit) and label in (0, 1), "Invalid BCE")
    return max(logit, 0.) - label * logit + math.log1p(math.exp(-abs(logit)))


def rng():
    algo, values, pos, gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(algo, values.tolist(), pos, gauss, cached),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])


def tensor_hash(values):
    h = hashlib.sha256()
    for x in values:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def proof(model, optimizer):
    return dict(parameters=tensor_hash(model.parameters()), bn=tensor_hash(model.buffers()),
                moments=tensor_hash(t for p in model.parameters() for t in optimizer.state[p].values()),
                gradient=tensor_hash(p.grad for p in model.parameters()))


def choose(history):
    return min(history, key=lambda r: (r["bce"], r["epoch"])) if history else None


@contextmanager
def writer(folder):
    import msvcrt

    with (folder / "writer.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def publish(path, state):
    tmp = path.with_suffix(".partial")
    marker = path.with_suffix(".json")
    require(not path.exists() and not marker.exists(), "Previous checkpoint exists")
    with tmp.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.rename(path)
    meta = dict(file=path.name, step=state["step"], sha256=digest(path), bytes=path.stat().st_size)
    tmp = marker.with_suffix(".pending")
    with tmp.open("x", encoding="utf8") as stream:
        json.dump(meta, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.rename(marker)
    require(read_json(marker) == meta, "Checkpoint marker not persisted")
    return meta


def read_state(path):
    require(path.suffix == ".pt" and not path.is_symlink(), "Invalid checkpoint path")
    meta = read_json(path.with_suffix(".json"))
    with path.open("rb") as stream:
        require(path.stat().st_size == meta["bytes"] and path.name == meta["file"]
                and hashlib.file_digest(stream, "sha256").hexdigest() == meta["sha256"],
                "Checkpoint digest or length mismatch")
        stream.seek(0)
        data = torch.load(stream, map_location="cpu", weights_only=True)
    require(data["step"] == meta["step"], "Marker step differs")
    return data, meta


def validate(data, model, opt, src, smoke, *, cpu_review=False):
    step = data["step"]
    require(type(step) is int and 0 < step <= END and (smoke or step % PER_EPOCH == 0),
            "Invalid checkpoint step")
    epoch, offset = divmod(step, PER_EPOCH)
    env = environment() if not cpu_review else data["environment"]
    if cpu_review:
        require(env["code"] == {name: digest(HERE / "sim" / name)
                                for name in ("g4_train.py", "g4_data.py", "g4_model.py")}, "CPU code mismatch")
    expected = dict(schema=1, config=config(), source=src.version, stats=src.stats,
                    environment=env, seed=SEED, scheduler=None, scaler=None,
                    smoke=smoke, epoch=epoch, next_batch=offset, threshold=.5)
    require(set(data) == set(expected) | {"model", "optimizer", "rng", "step", "history", "best",
                                           "permutation", "sampler", "previous", "logs"},
            "Checkpoint structure")
    require(fingerprint({k: data[k] for k in expected}) == fingerprint(expected), "Incompatible checkpoint")
    history = data["history"]
    require(len(history) == epoch and data["best"] == choose(history), "Candidate history mismatch")
    for i, h in enumerate(history, 1):
        require(h["epoch"] == i and len(h["logits"]) == 50 and h["ids"] == src.ids["val"],
                "Candidate sequence mismatch")
        loss = math.fsum(bce(z, src.labels[k]) for k, z in zip(h["ids"], h["logits"], strict=True))/50
        require(loss == h["bce"], "Candidate BCE differs")
    sampler = torch.Generator().manual_seed(SEED)
    for _ in range(epoch + 1):
        perm = torch.randperm(200, generator=sampler).tolist()
    require(data["permutation"] == perm and torch.equal(data["sampler"], sampler.get_state()),
            "Wrong shuffle order")
    require(set(data["model"]) == set(model.state_dict()), "Model keys differ")
    for key, x in model.state_dict().items():
        value = data["model"][key]
        require(value.dtype == x.dtype and value.shape == x.shape and torch.isfinite(value).all(),
                f"Invalid model tensor {key}")
        if key in ("mean", "processor_std"):
            require(torch.equal(value, x.cpu()), "Normalization buffer differs")
        if key.endswith("num_batches_tracked"):
            require(value.item() == step, "BN counter mismatch")
    saved = data["optimizer"]
    require(saved["param_groups"] == opt.state_dict()["param_groups"]
            and set(saved["state"]) == set(range(len(list(model.parameters())))), "Optimizer mismatch")
    for i, p in enumerate(model.parameters()):
        s = saved["state"][i]
        require(set(s) == {"step", "exp_avg", "exp_avg_sq"} and s["step"].item() == step,
                "Optimizer step mismatch")
        for key in ("exp_avg", "exp_avg_sq"):
            v = s[key]
            require(v.dtype == p.dtype and v.shape == p.shape and torch.isfinite(v).all()
                    and (key != "exp_avg_sq" or (v >= 0).all()), "Invalid optimizer moments")


class Experiment:
    def __init__(self, src, smoke):
        initialize()
        self.src, self.smoke = src, smoke
        self.model = Decision(src.stats).to(DEVICE)
        c = config()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"], betas=tuple(c["betas"]),
                                     weight_decay=c["weight_decay"], eps=c["eps"])
        self.sampler = torch.Generator().manual_seed(SEED)
        self.shuffle()
        self.step = 0
        self.history = []
        self.previous = None

    def shuffle(self):
        self.order = torch.randperm(200, generator=self.sampler).tolist()

    def save(self, path):
        names = ["steps.jsonl"] + (["validation.jsonl", "history.jsonl"] if self.history else [])
        logs = {name: dict(bytes=(path.parent/name).stat().st_size, sha256=digest(path.parent/name))
                for name in names}
        return publish(path, dict(schema=1, config=config(), source=self.src.version, stats=self.src.stats,
                                  environment=environment(), seed=SEED, scheduler=None, scaler=None,
                                  smoke=self.smoke, epoch=self.step//PER_EPOCH, next_batch=self.step%PER_EPOCH,
                                  step=self.step, threshold=.5, model=self.model.state_dict(),
                                  optimizer=self.opt.state_dict(), rng=rng(), history=self.history,
                                  best=choose(self.history), previous=self.previous, logs=logs,
                                  permutation=self.order, sampler=self.sampler.get_state()))

    def load(self, path):
        state, meta = read_state(path)
        validate(state, self.model, self.opt, self.src, self.smoke)
        self.model.load_state_dict(state["model"], strict=True)
        self.opt.load_state_dict(state["optimizer"])
        self.sampler.set_state(state["sampler"])
        self.order, self.step = state["permutation"], state["step"]
        self.history = state["history"]
        self.previous = meta
        restore(state["rng"])
        restored = rng()
        for key in ("python", "numpy"):
            require(restored[key] == state["rng"][key], f"Unrestorable RNG {key}")
        for key in ("cpu", "cuda"):
            require(torch.equal(restored[key], state["rng"][key]), f"Unrestorable RNG {key}")
        return meta

    def update(self, fast):
        start = sync()
        i = (self.step % PER_EPOCH) * BATCH
        keys = [self.src.ids["train"][idx] for idx in self.order[i:i+BATCH]]
        pixels, mask = self.src.batch(keys, "11", DEVICE, fast)
        loaded = sync()
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        logits = self.model(pixels, mask)
        target = torch.tensor([self.src.labels[k] for k in keys], device=DEVICE, dtype=torch.float32)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        require(torch.isfinite(loss), "Nonfinite training BCE")
        loss.backward()
        norm = torch.nn.utils.get_total_norm([p.grad for p in self.model.parameters()], error_if_nonfinite=True)
        self.opt.step()
        self.step += 1
        finish = sync()
        return dict(step=self.step, ids=keys, loss=loss.item(), gradient_norm=norm.item(),
                    wall_s=finish-start, loading_s=loaded-start)

    @torch.inference_mode()
    def validation(self, folder):
        self.model.eval()
        ids = self.src.ids["val"]
        rows = []
        for i in range(0, len(ids), BATCH):
            keys = ids[i:i+BATCH]
            rows.extend(self.model.predict(*self.src.batch(keys, "11", DEVICE)))
        epoch = self.step//PER_EPOCH
        require(len(rows) == 50 and all(row["status"] == "PUBLISHED" for row in rows), "Incomplete validation")
        # Persist all predictions and flush them before joining any validation targets.
        log(folder / "validation.jsonl", epoch=epoch, step=self.step, ids=ids, predictions=rows)
        logits = [r["logit"] for r in rows]
        loss = math.fsum(bce(z, self.src.labels[k]) for k, z in zip(ids, logits, strict=True))/50
        self.history.append(dict(epoch=epoch, ids=ids, logits=logits, bce=loss))
        return loss


def speed(folder, step, times, valid, saved, first_update, committed, reload_s):
    recent = times[-10:] if step == 15 else times[-PER_EPOCH:]
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free",
                                   "--format=csv,noheader,nounits"], text=True).strip()
    rate = 1/statistics.mean(recent)
    cumulative = 1/statistics.mean(times)
    fields = dict(kst=stamp(), step=step, committed=committed, remaining=END-step, total=END,
                  step_s=rate, pairs_s=rate*BATCH, images_s=rate*BATCH*2, batch=BATCH,
                  cumulative_step_s=cumulative, interval_steps=len(recent), std_s=statistics.pstdev(recent),
                  min_s=min(recent), max_s=max(recent), elapsed_s=CLOCK()-first_update,
                  gpu=torch.cuda.get_device_name(), gpu_busy_pct_used_free_mib=gpu,
                  peak_allocated=torch.cuda.max_memory_allocated(), validation_s=valid or None,
                  save_s=saved or None, reload_s=reload_s, train_remaining_s=(END-step)/cumulative,
                  estimated_remaining_validation_save_s=(
                      (20-step//PER_EPOCH)*(statistics.mean(valid)+statistics.mean(saved)) if saved else None))
    log(folder / "timing.jsonl", **fields)
    print(json.dumps(fields), flush=True)


def inherit_committed(resume, folder, exp):
    """Copy the verified prefix only. Every resumed run is itself a complete recovery source."""
    path = resume
    expected = exp.previous
    inherited = []
    while expected is not None:
        state, marker = read_state(path)
        validate(state, exp.model, exp.opt, exp.src, exp.smoke)
        step = marker["step"]
        require(marker == expected and path.name == f"step-{step:04}.pt" and
                state["history"] == exp.history[:step//PER_EPOCH], "Broken checkpoint chain")
        if not inherited:
            names = {"steps.jsonl"} | ({"validation.jsonl", "history.jsonl"} if exp.history else set())
            require(set(state["logs"]) == names, "Wrong log inventory")
            for name, proof in state["logs"].items():
                with (path.parent/name).open("rb") as stream:
                    prefix = stream.read(proof["bytes"])
                require(len(prefix) == proof["bytes"] and hashlib.sha256(prefix).hexdigest() == proof["sha256"],
                        "Committed log prefix mismatch")
                require(len(prefix.splitlines()) == (step if name == "steps.jsonl" else len(exp.history)),
                        "Incomplete committed log")
                with (folder/name).open("xb") as stream:
                    stream.write(prefix)
        for original in (path, path.with_suffix(".json")):
            dest = folder / original.name
            require(not dest.exists(), "Overlapping recovery output")
            shutil.copyfile(original, dest)
        require(digest(folder/path.name) == marker["sha256"]
                and read_json((folder/path.name).with_suffix(".json")) == marker, "Recovery copy mismatch")
        inherited.append(step)
        expected = state["previous"]
        if expected is not None:
            previous = expected["step"]
            require(0 < previous < step and (exp.smoke or previous == step-PER_EPOCH),
                    "Checkpoint order mismatch")
            path = resume.parent / f"step-{previous:04}.pt"
    require(exp.smoke or inherited[-1] == PER_EPOCH, "Missing early candidate")
    write_json(folder / "inherited.json", dict(source=str(resume.resolve()), steps=inherited,
                                               committed_updates=exp.step, prefix_only=True))


def run_training(src, folder, resume=None, *, smoke=False, stop=END, fast=True, interrupt=False):
    require(stop <= END and (smoke or stop == END), "Invalid stop")
    with writer(folder):
        exp = Experiment(src, smoke)
        reload_s = None
        if resume is not None:
            start = sync()
            exp.load(resume)
            inherit_committed(resume, folder, exp)
            reload_s = sync()-start
        require(exp.step < stop or (not smoke and exp.step == stop and
                not (resume.parent/"selection.json").exists()), "No remaining updates")
        start = sync()
        event = dict(kst=stamp(), smoke=smoke, pid=os.getpid(), resume=str(resume) if resume else None,
                     resumed_step=exp.step, environment=environment(), versions=src.version, stop=stop,
                     reload_s=reload_s, initial_parameters=tensor_hash(exp.model.parameters()),
                     initial_bn=tensor_hash(exp.model.buffers()), session=src.session)
        write_json(folder / "start.json", event)
        print(json.dumps(event), flush=True)
        times, valid, saved = [], [], []
        committed = exp.step
        while exp.step < stop:
            row = exp.update(fast)
            step = exp.step
            if smoke and step in (1, 2, 3, 25, 26):
                row.update(proof(exp.model, exp.opt))
                exp.model.eval()
                pixels, mask = src.batch(src.ids["train"][:BATCH], "11", DEVICE, fast)
                row["eval"] = exp.model.predict(pixels, mask)
            log(folder / "steps.jsonl", kst=stamp(), **row)
            if step > 5:
                times.append(row["wall_s"])
            if not smoke and step == 15:
                speed(folder, step, times, valid, saved, start, committed, reload_s)
            if step % PER_EPOCH == 0:
                t = sync()
                loss = exp.validation(folder)
                valid.append(sync()-t)
                exp.shuffle()
                log(folder / "history.jsonl", epoch=step//PER_EPOCH, bce=loss)
            if step % PER_EPOCH == 0 or (smoke and step == stop):
                t = sync()
                path = folder / f"step-{step:04}.pt"
                exp.previous = exp.save(path)
                saved.append(sync()-t)
                committed = step
                if not smoke:
                    speed(folder, step, times, valid, saved, start, committed, reload_s)
            if interrupt and step == stop:
                # TEST_ONLY abrupt process exit with an incomplete next file.
                with (folder / "interrupted.partial").open("xb") as stream:
                    with path.open("rb") as source:
                        stream.write(source.read(65536))
                    stream.flush()
                    os.fsync(stream.fileno())
                    os._exit(71)
        if not smoke:
            best = choose(exp.history)
            epoch = best["epoch"]
            selected = folder / f"step-{epoch*PER_EPOCH:04}.pt"
            t = sync()
            meta = exp.load(selected)
            require(exp.step == epoch*PER_EPOCH and exp.history[-1] == best, "Selected model differs")
            write_json(folder / "selection.json", dict(epoch=epoch, bce=best["bce"],
                                                      checkpoint=str(selected.resolve()), marker=meta,
                                                      reload_s=sync()-t, rule=config()["selection"]))
            print(json.dumps(read_json(folder / "selection.json")), flush=True)
        return exp


def child(folder, name, command, expected=0):
    t = CLOCK()
    with (folder / (name+".out")).open("xb") as out, (folder / (name+".err")).open("xb") as err:
        p = subprocess.Popen(command, stdout=out, stderr=err)
        rc = p.wait()
    log(folder / "children.jsonl", argv=list(map(str, command)), pid=p.pid, rc=rc, expected=expected,
        seconds=CLOCK()-t, kst=stamp(), tag=name)
    print(name, rc, flush=True)
    require(rc == expected, f"{name}: exit {rc}, see {folder}")


def compare_smoke(a, b, steps):
    def rows(folder):
        return {r["step"]: r for r in map(json.loads, (folder/"steps.jsonl").read_bytes().splitlines())}
    left, right = rows(a), rows(b)
    for step in steps:
        for key in ("ids", "step", "loss", "gradient_norm", "gradient", "parameters", "bn", "moments", "eval"):
            require(left[step][key] == right[step][key], f"Resume {b} mismatch step={step} field={key}")


def bad_cases(folder, source, src):
    """TEST_ONLY independent, refreshed-marker corruptions. Retain every rejected file."""
    out = folder / "TEST_ONLY_invalid"
    out.mkdir()
    data, meta = read_state(source)
    for case in ("missing", "marker", "truncated", "sha", "keys", "shape", "nonfinite", "split",
                 "seed", "config", "stats", "step", "moment", "sampler"):
        dst = out / (case+".pt")
        if case == "missing":
            write_json(dst.with_suffix(".json"), dict(meta, file=dst.name))
        elif case == "marker":
            with source.open("rb") as f:
                dst.write_bytes(f.read(256))
        elif case in ("truncated", "sha"):
            with source.open("rb") as f:
                dst.write_bytes(f.read(256))
            write_json(dst.with_suffix(".json"), dict(meta, file=dst.name,
                                                      bytes=256 if case == "sha" else meta["bytes"]))
        else:
            data, _ = read_state(source)
            if case == "keys":
                del data["model"]["head.weight"]
            elif case == "shape":
                data["model"]["head.weight"] = torch.zeros(1, 1)
            elif case == "nonfinite":
                data["model"]["head.bias"][0] = float("nan")
            elif case == "split":
                data["source"]["split"] = "TEST_ONLY"
            elif case == "seed":
                data["seed"] += 1
            elif case == "config":
                data["config"]["batch_size"] = 4
            elif case == "stats":
                data["stats"]["mean"][0] = 0.
            elif case == "step":
                data["step"] += 1
            elif case == "moment":
                data["optimizer"]["state"][0]["exp_avg"].fill_(float("nan"))
            else:
                data["permutation"].reverse()
            publish(dst, data)
    # Run all failures in one fresh process. A case is counted only when the production check rejects it.
    child(folder, "invalid", [sys.executable, "-B", "-u", "-m", "sim.g4_train", "invalid", src.root, out], 72)
    results = read_json(out / "rejected.json")
    require(len(results) == 14, "Missing negative cases")
    return results


def smoke_suite(src, folder):
    command = [sys.executable, "-B", "-u", "-m", "sim.g4_train", "smoke", src.root]
    uninterrupted = folder/"continuous"
    uninterrupted.mkdir()
    with writer(folder):
        child(folder, "busy", [sys.executable, "-B", "-u", "-m", "sim.g4_train", "busy",
                               src.root, folder], 73)
        run_training(src, uninterrupted, smoke=True, stop=26)
        torch.cuda.empty_cache()
    child(folder, "reference", command+[folder/"reference", "3", "base"])
    child(folder, "first", command+[folder/"first", "2", "interrupt"], 71)
    mid = folder/"first/step-0002.pt"
    require((folder/"first/interrupted.partial").stat().st_size == 65536, "Missing partial checkpoint")
    child(folder, "after2", command+[folder/"after2", "26", "resume", mid])
    child(folder, "after25", command+[folder/"after25", "26", "resume", folder/"after2/step-0025.pt"])
    for name, steps in (("reference", (1,2,3)), ("first", (1,2)), ("after2", (3,25,26)), ("after25", (26,))):
        compare_smoke(uninterrupted, folder/name, steps)
    for f in ("history.jsonl", "validation.jsonl"):
        require((uninterrupted/f).read_bytes() == (folder/"after2"/f).read_bytes(), "History changed")
    for other in ("after2", "after25"):
        left, _ = read_state(uninterrupted/"step-0026.pt")
        right, _ = read_state(folder/other/"step-0026.pt")
        for key in ("history", "best", "step", "permutation"):
            require(left[key] == right[key], "State changed: "+key)
        for key in ("cpu", "cuda"):
            require(torch.equal(left["rng"][key], right["rng"][key]), "RNG changed: "+key)
        for key in ("numpy", "python"):
            require(left["rng"][key] == right["rng"][key], "RNG changed: "+key)
    errors = bad_cases(folder, mid, src)
    write_json(folder/"resume.json", dict(errors=errors, interrupted=71, busy=73, mid=2, boundary=25,
                                         compared=[1,2,3,25,26], history_identical=True, source=src.version,
                                         env=environment()))


def execute(src, args):
    for block, n, pairs, counts in (("development", 250, 250, [75015,18782,33200,8300]),
                                    ("pilot", 20, 10, [3762,3320])):
        reports = list((src.root / "exports").glob(block+"-reload-*.json"))
        require(len(reports) == 1, f"Need one isolated {block} audit result")
        result = read_json(reports[0])
        require(result["block"] == block and result["eligible"] == n and result["b_pairs"] == pairs
                and [result["policy"][k]["frames"] for k in sorted(result["policy"])] == counts
                and Path(result["export_manifest"]) == src.root/"exports"/block/"COMMITTED.json",
                "Wrong or incomplete G3 audit")
    require(args.inputs is not None, "Specify verified --inputs output")
    entry = read_json(args.inputs / "complete.json")
    require(entry["command"] == "inputs" and entry["source"] == src.version and
            read_json(args.inputs / "negative.json")["clean_before_after"], "Invalid input evidence")
    rows = list(map(json.loads, (args.inputs / "inputs.jsonl").read_bytes().splitlines()))
    require([r["key"] for r in rows] == list(src.rows) and all(r["max_error"] == 0 for r in rows),
            "Missing full input comparison")
    if args.command == "resume-smoke":
        smoke_suite(src, args.out)
    else:
        require(args.smoke is not None, "Specify verified --smoke output")
        receipt = read_json(args.smoke / "resume.json")
        require(read_json(args.smoke / "complete.json")["command"] == "resume-smoke"
                and receipt["source"] == src.version and receipt["env"] == environment()
                and receipt["history_identical"] and len(receipt["errors"]) == 14,
                "Missing recovery smoke")
        run_training(src, args.out, args.resume)


if __name__ == "__main__":
    from sim.g4_data import Sources

    op, root, dest, *rest = sys.argv[1:]
    out = Path(dest)
    if op == "busy":
        try:
            with writer(out):
                raise AssertionError("Duplicate writer acquired")
        except PermissionError as exc:
            print(exc)
            sys.exit(73)
    with Sources(Path(root), role="recovery") as sources:
        if op == "smoke":
            out.mkdir()
            run_training(sources, out, Path(rest[2]) if len(rest) == 3 else None, smoke=True,
                         stop=int(rest[0]), fast=rest[1] != "base", interrupt=rest[1] == "interrupt")
        elif op == "invalid":
            experiment = Experiment(sources, True)
            rejected = {}
            names = {p.stem for p in out.iterdir()}
            for name in sorted(names):
                try:
                    experiment.load(out / (name+".pt"))
                except (ValueError, FileNotFoundError) as exc:
                    rejected[name] = str(exc)
                else:
                    raise AssertionError(name+" was accepted")
            write_json(out / "rejected.json", rejected)
            sys.exit(72)
        else:
            raise ValueError("Unknown smoke action")
