"""Deterministic ACT-Scan training, recovery and offline selection."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

from sim.g3_raw import require
from sim.g3_split import digest, read_json, write_json
from sim.g4_data import HERE, fingerprint
from sim.g4_train import (child, log, publish, read_state, restore, rng, stamp, sync,
                          tensor_hash, writer)
from sim.g5_data import Sources, N, SCHEDULE, compare, hashes
from sim.g5_policy import ACTPolicy, Processor, STATE, OBS, VIEWS, config, predict, settings

PER = 4689
TOTAL = 2 * PER
SEED = 510051
BATCH = 16
SAVES = (1500, 3000, 4500, PER)
SOURCES = ("configs/g5.json", "sim/g5_train.py", "sim/g5_data.py", "sim/g5_policy.py",
           "tools/check_g5.py", "sim/g3_audit.py", "sim/g3_dataset.py", "sim/g3_raw.py",
           "sim/g3_split.py", "sim/g4_train.py", "sim/g4_data.py")


def revision():
    return dict(code={s: digest(HERE / s) for s in SOURCES}, python=sys.version,
                packages={s: importlib.metadata.version(s) for s in
                          ("lerobot", "torch", "torchvision", "numpy", "datasets", "pyarrow", "pillow")},
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())


def initialize(device="cuda"):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        require(torch.cuda.device_count() == 1 and "5060" in torch.cuda.get_device_name()
                and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Wrong GPU/environment")
        torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def permutation(epoch):
    return torch.randperm(N["train"], generator=torch.Generator().manual_seed(SEED + epoch))


def checksum(value):
    h = hashlib.sha256()

    def feed(x):
        if isinstance(x, torch.Tensor):
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x):
                feed(k)
                feed(x[k])
        elif isinstance(x, (tuple, list)):
            for item in x:
                feed(item)
        else:
            h.update(repr(x).encode())
        h.update(b"\x00")
    feed(value)
    return h.hexdigest()


def optimizer(policy):
    return torch.optim.AdamW(policy.parameters(), lr=1e-4, betas=(.9, .999), eps=1e-8,
                             weight_decay=1e-4)


def experiment(src, smoke):
    return dict(stage="G5", TEST_ONLY=smoke, seed=SEED, code=revision(), settings=settings(),
                stats=src.stats, source=src.version, split=N, schedule=SCHEDULE,
                scheduler=None, scaler=None, device=torch.cuda.get_device_name())


def validate(state, exp):
    require(state["experiment"] == exp, "Unrelated checkpoint")
    step = state["step"]
    epoch, last = divmod(step - 1, PER)
    epoch += 1
    last += 1
    require(type(step) is int and 0 < step <= TOTAL and state["epoch"] == epoch and
            state["position"] == min(last * BATCH, N["train"]) and
            torch.equal(state["sampler"], permutation(epoch)), "Sampler mismatch")
    require((step in (2, 4) if exp["TEST_ONLY"] else last in SAVES), "Invalid save point")
    require([v["epoch"] for v in state["history"]] == list(range(1, step // PER + 1)),
            "Validation history error")
    require(state["proof"] == checksum({k: v for k, v in state.items() if k != "proof"}),
            "Semantic checkpoint mismatch")
    m = ACTPolicy(config("cpu"))
    m.load_state_dict(state["model"], strict=True)
    opt = optimizer(m)
    group, = state["optimizer"]["param_groups"]
    require(group == opt.state_dict()["param_groups"][0], "Optimizer settings mismatch")
    opt.load_state_dict(state["optimizer"])
    for p in m.parameters():
        s = opt.state.get(p)
        if s:
            require(s["step"].item() == step and s["exp_avg"].shape == s["exp_avg_sq"].shape == p.shape
                    and torch.isfinite(s["exp_avg"]).all() and torch.isfinite(s["exp_avg_sq"]).all(),
                    "Invalid optimizer")
    require(len(opt.state) > 0 and all(torch.isfinite(t).all() for t in m.state_dict().values()),
            "Invalid model")
    return m


def batch(src, split, ids, proc):
    x = src.batch(split, ids)
    return {k: v.to("cuda") for k, v in proc.manual(x).items()}


def observation(x):
    return {k: x[k] for k in OBS}


def validate_epoch(src, model, proc, folder, epoch):
    start = sync()
    model.eval()
    outputs, masks, targets, axes, errors = [], [], [], [], []
    for i in range(0, N["val"], BATCH):
        indices = np.arange(i, min(i+BATCH, N["val"]))
        x = batch(src, "val", indices, proc)
        prediction = predict(model, observation(x)).cpu()
        target = x["action"].cpu()
        mask = x["action_is_pad"].cpu()
        valid = (~mask).unsqueeze(-1)
        errors.append(((prediction.double()-target.double()).abs()*valid).sum((1, 2)))
        axes.append(((proc.undo(prediction).double()-proc.undo(target).double()).abs()*valid).sum(1))
        outputs.append(prediction)
        targets.append(target)
        masks.append(mask)
    path = folder / f"val-{epoch}.npz"
    num = torch.cat(errors).numpy()
    denom = (~torch.cat(masks)).sum(1).numpy()*7
    with path.open("xb") as f:
        np.savez(f, predictions=torch.cat(outputs).numpy(), pad=torch.cat(masks).numpy(),
                 target=torch.cat(targets).numpy(), axis_abs=torch.cat(axes).numpy(),
                 numerator=num, denominator=denom)
    score = math.fsum(num)/int(denom.sum())
    require(len(num) == N["val"] and np.all(denom > 0) and math.isfinite(score), "Invalid validation")
    return dict(epoch=epoch, sha256=digest(path), rows=len(num), numerator=math.fsum(num),
                denominator=int(denom.sum()), score=score, seconds=sync()-start)


def save(folder, step, exp, model, opt, history, sampler, probe, interrupt):
    epoch, offset = divmod(step-1, PER)
    state = dict(experiment=exp, step=step, epoch=epoch+1, sampler=sampler,
                 position=min((offset+1)*BATCH, N["train"]), model=model.state_dict(),
                 optimizer=opt.state_dict(), rng=rng(), history=history, probe=probe)
    state["proof"] = checksum(state)
    path = folder / f"step-{step:04d}.pt"
    if interrupt:
        with path.with_suffix(".partial").open("xb") as f:
            class Cut:
                def write(self, b):
                    n = f.write(b)
                    if f.tell() >= 1048576:
                        f.flush()
                        os.fsync(f)
                        os._exit(73)
                    return n
                def flush(self):
                    f.flush()
            torch.save(state, Cut())
        raise AssertionError("Save interruption missing")
    marker = publish(path, state)
    loaded, check = read_state(path)
    require(marker == check and loaded["proof"] == state["proof"], "Reload failure")
    validate(loaded, exp)
    restore(state["rng"])
    return marker


def report(folder, step, times, history, saved):
    fps = len(times) / sum(times)
    free, total = torch.cuda.mem_get_info()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.free",
                                   "--format=csv,noheader"], text=True).strip()
    row = dict(kst=stamp(), step=step, remaining=TOTAL-step, total=TOTAL, batch=BATCH,
               step_s=fps, sample_s=(len(times)*BATCH-9*(step//PER))/sum(times),
               image_s=2*(len(times)*BATCH-9*(step//PER))/sum(times), gpu=gpu,
               seconds_min=min(times), seconds_max=max(times), free=free, memory=total,
               peak=torch.cuda.max_memory_allocated(), train_remaining_s=(TOTAL-step)/fps,
               validation_s=[h["seconds"] for h in history], saves_s=saved,
               validation_estimate_s=(2-len(history))*history[-1]["seconds"] if history else None,
               save_estimate_s=(8-len(saved))*sum(saved)/len(saved) if saved else None)
    log(folder/"speed.jsonl", **row)
    print(json.dumps(row), flush=True)


def fresh_examples(src, ids):
    """Read a small diagnostic slice directly from the approved LeRobot image parquet."""
    import io
    import pyarrow.parquet as pq
    from PIL import Image
    from sim.g3_dataset import chunk_targets
    from sim.g5_data import linked

    folder = src.a / "train"
    links = list(map(json.loads, (folder / "links.jsonl").read_bytes().splitlines()))
    linked(links)
    shots, actions = {}, []
    base = 0
    wanted = set(map(int, ids))
    for path in sorted(folder.glob("data/chunk-*/*.parquet")):
        f = pq.ParquetFile(path)
        actions.extend(f.read(columns=["action"])["action"].to_pylist())
        for g in range(f.num_row_groups):
            end = base + f.metadata.row_group(g).num_rows
            take = sorted(i for i in wanted if base <= i < end)
            if take:
                tab = f.read_row_group(g, columns=[*OBS, "index"])
                for row in tab.take([i-base for i in take]).to_pylist():
                    pics = {k: torch.from_numpy(np.array(Image.open(io.BytesIO(row[k]["bytes"]))))
                            .permute(2, 0, 1).contiguous().float()/255 for k in VIEWS}
                    shots[row["index"]] = {**pics, STATE: torch.tensor(row[STATE])}
            base = end
    require(len(actions) == N["train"] and set(shots) == wanted, "Unaligned diagnostic sample")
    actions = np.asarray(actions, np.float32)
    for i, item in shots.items():
        chunk, mask = chunk_targets(actions, i, links[i]["remaining"])
        item.update(action=torch.from_numpy(chunk), action_is_pad=torch.from_numpy(mask))
    return shots


def diagnostic_batch(shots, ids, proc):
    raw = {k: torch.stack([shots[int(i)][k] for i in ids]) for k in next(iter(shots.values()))}
    return {k: v.cuda() for k, v in proc.manual(raw).items()}


def update(model, opt, x, detailed):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss, parts = model(x)
    require(torch.isfinite(loss).item(), "Nonfinite ACT loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    require(norm.item() > 0, "No gradient")
    head = model.model.action_head.weight
    before = head.detach().clone()
    opt.step()
    require(not torch.equal(head, before) and torch.isfinite(head).all().item(), "Invalid parameter update")
    result = dict(loss=loss.item(), norm=norm.item(), **parts)
    if detailed:
        result.update(model=checksum(model.state_dict()), optimizer=checksum(opt.state_dict()),
                      gradient=tensor_hash(p.grad for p in model.parameters() if p.grad is not None),
                      rng=checksum(rng()), inputs=hashes(x),
                      prediction=tensor_hash([predict(model, observation(x))]))
    return result


def train(src, folder, stop, smoke=False, resume=None, interrupt=False, diagnostic=False):
    initialize()
    exp = experiment(src, smoke)
    model = ACTPolicy(config("cuda")).cuda()
    model.config.save_pretrained(folder)
    opt = optimizer(model)
    proc = Processor(src.stats, "cpu")
    start = 0
    history = []
    if resume:
        state, marker = read_state(resume)
        validate(state, exp)
        start = state["step"]
        require(0 < start < stop, "Resume outside experiment")
        for record in state["history"]:
            f = resume.parent / f"val-{record['epoch']}.npz"
            require(digest(f) == record["sha256"], "Changed validation record")
            ck = resume.parent / f"step-{PER*record['epoch']:04d}.pt"
            candidate, _ = read_state(ck)
            validate(candidate, exp)
            require(candidate["history"][-1] == record, "Changed resume candidate")
            if not diagnostic:
                import shutil
                for file in (f, ck, ck.with_suffix(".json")):
                    shutil.copyfile(file, folder/file.name)
                    require(digest(file)==digest(folder/file.name), "Inherited file mismatch")
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        restore(state["rng"])
        write_json(folder / "resume.json", dict(previous=str(resume), marker=marker))
        del state
    detail = smoke or diagnostic
    shots = fresh_examples(src, permutation(start//PER+1)[:64].tolist()) if detail else None
    times, saved = [], []
    print("TEST_ONLY" if detail else "TRAIN", stamp(), start, stop, torch.cuda.get_device_name(), flush=True)
    sampler = None
    for step in range(start+1, stop+1):
        epoch, offset = divmod(step-1, PER)
        if offset == 0 or sampler is None:
            sampler = permutation(epoch+1)
        t = sync()
        ids = sampler[offset*BATCH:(offset+1)*BATCH].numpy()
        x = diagnostic_batch(shots, ids, proc) if detail else batch(src, "train", ids, proc)
        result = update(model, opt, x, detail or step == PER+1)
        duration = sync()-t
        log(folder/"updates.jsonl", step=step, epoch=epoch+1, indices=ids.tolist(), seconds=duration, **result)
        if step > 5:
            times.append(duration)
        if not detail and step == 15:
            report(folder, step, times, history, saved)
        if offset+1 == PER:
            history.append(validate_epoch(src, model, proc, folder, epoch+1))
            print("validation", history[-1], flush=True)
        if (smoke and step == stop) or (not detail and offset+1 in SAVES):
            t = sync()
            src.verify()
            require(experiment(src, smoke) == exp, "Training code changed")
            probe = tensor_hash([predict(model, observation(x))])
            marker = save(folder, step, exp, model, opt, history, sampler, probe, interrupt)
            saved.append(sync()-t)
            log(folder/"saved.jsonl", kst=stamp(), marker=marker, seconds=saved[-1])
            if not smoke:
                report(folder, step, times, history, saved)
    src.verify()
    if not detail:
        select(src, folder, exp)
    write_json(folder/"complete.json", dict(step=stop, TEST_ONLY=detail, history=history, kst=stamp()))


def select(src, folder, exp):
    checked = []
    proc = Processor(src.stats, "cpu")
    for epoch in (1, 2):
        ck = folder / f"step-{epoch*PER:04d}.pt"
        state, marker = read_state(ck)
        model = validate(state, exp).cuda()
        ids = permutation(epoch)[-7:].numpy()
        probe = predict(model, observation(batch(src, "train", ids, proc)))
        require(tensor_hash([probe]) == state["probe"], "Reload inference changed")
        record = state["history"][-1]
        val = folder/f"val-{epoch}.npz"
        require(record["epoch"] == epoch and digest(val) == record["sha256"], "Wrong validation")
        with np.load(val, allow_pickle=False) as data:
            diff = np.abs(data["predictions"].astype(np.float64)-data["target"].astype(np.float64))
            valid = ~data["pad"]
            num = (diff * valid[..., None]).sum((1, 2))
            den = valid.sum(1)*7
            require(len(num) == N["val"] and np.array_equal(den, data["denominator"]) and
                    np.array_equal(num, data["numerator"]) and
                    math.fsum(num)/int(den.sum()) == record["score"], "Validation arithmetic")
        checked.append(dict(**record, checkpoint=ck.name, marker=marker, proof=state["proof"]))
        del model, state
    write_json(folder/"selection.json", dict(candidates=checked, selected=min(
        checked, key=lambda r: (r["score"], r["epoch"]))))


def selected(path, device, source=None):
    path = Path(path)
    require(path.resolve() == path.absolute() and path.stat().st_nlink == 1, "Checkpoint alias")
    folder = path.parent
    done = read_json(folder/"complete.json")
    selection = read_json(folder/"selection.json")
    choices = selection["candidates"]
    require(done["step"] == TOTAL and done["TEST_ONLY"] is False and
            [r["epoch"] for r in choices] == [1, 2] and
            selection["selected"] == min(choices, key=lambda r: (r["score"], r["epoch"])) and
            selection["selected"]["checkpoint"] == path.name, "Unselected candidate")
    require(len(done["history"]) == 2, "Incomplete validation history")
    current = revision()
    legacy = dict(current, code={**current["code"], "sim/g5_train.py":
                  "0e6725cefd4ea71cd0cac0f45ecf709eec3fe2ca8b70f6e747811c82467ee03e"})
    archived = (
        ("cf909026393a52ad3a3d8f461ef08e2a1244ab248e4f689d15084481fcf2b4bc",
         "2420528802db9a3e7731cadb9a2414532e4d14d5842d0e6bb095a71f0d7df493"),
        ("8a5856bc1bec74523133674f05c5ba8811cbd52e0b5c2f193b8339078b9ec3c1",
         "c4d430e57e380743c460275d8968d728187a9b634895f507ef27b3cf262d0317"))
    for epoch, c in enumerate(choices, 1):
        ck = folder / f"step-{PER*epoch:04d}.pt"
        val = folder / f"val-{epoch}.npz"
        for file in (ck, ck.with_suffix(".json"), val):
            require(file.resolve()==file.absolute() and file.stat().st_nlink==1, "Candidate alias")
        state, marker = read_state(ck)
        if epoch == 1:
            exp = state["experiment"]
        require(state["experiment"] == exp and state["step"] == epoch*PER and
                state["history"] == done["history"][:epoch], "Candidate experiment/history")
        record = state["history"][-1]
        require(c == dict(**record, checkpoint=ck.name, marker=marker, proof=state["proof"]) and
                digest(val)==record["sha256"], "Candidate drift")
        require(exp["code"] == current or
                (exp["code"] == legacy and (marker["sha256"], record["sha256"]) == archived[epoch-1]),
                "Unverified training revision")
        with np.load(val, allow_pickle=False) as data:
            pred, target, pad = (data[k] for k in ("predictions", "target", "pad"))
            n = N["val"]
            require(pred.shape == target.shape == (n,20,7) and pad.shape == (n,20)
                    and pad.dtype == np.bool_ and not pad[:,0].any() and not (pad[:,:-1]&~pad[:,1:]).any()
                    and data["axis_abs"].shape == (n,7)
                    and all(np.isfinite(data[k]).all() for k in data.files), "Invalid validation array")
            if epoch == 1:
                labels = target, pad
            else:
                require(np.array_equal(target, labels[0]) and np.array_equal(pad, labels[1]), "Val drift")
            num = (np.abs(pred.astype(float)-target.astype(float))*(~pad)[...,None]).sum((1,2))
            den = (~pad).sum(1)*7
            require(np.array_equal(num,data["numerator"]) and np.array_equal(den,data["denominator"])
                    and record["rows"]==n and record["denominator"]==int(den.sum())==2237480
                    and record["numerator"]==math.fsum(num)
                    and record["score"]==math.fsum(num)/int(den.sum()), "Validation arithmetic")
        model = validate(state, exp)
        if ck == path:
            chosen = model, marker
        del state, model
    model, marker = chosen
    require(exp["stage"]=="G5" and exp["TEST_ONLY"] is False and exp["settings"]==settings()
            and exp["seed"]==SEED and exp["schedule"]==SCHEDULE
            and exp["split"]==N and
            (source is None or source.stats == exp["stats"] and source.version == exp["source"]),
            "Incompatible checkpoint")
    return model.to(device).eval(), Processor(exp["stats"], "cpu"), marker


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def prove(left, right):
    for a, b in zip(left, right, strict=True):
        require({k:v for k,v in a.items() if k != "seconds"} ==
                {k:v for k,v in b.items() if k != "seconds"}, "Different update after restore")


def worker(a, mode):
    initialize()
    detail = mode != "formal"
    with writer(a.out), Sources(a.root, None if detail else a.cache, a.inputs) as src:
        receipt = read_json(a.inputs/"receipt.json")
        require(receipt["source"] == src.source and receipt["manifest"] == src.version, "Inputs changed")
        if not detail:
            src.load(receipt)
        train(src, a.out, {"formal": TOTAL, "half": 2, "interrupt": 2, "full": 4,
                           "restart": 4, "diagnostic": PER+1}[mode],
              smoke=mode not in ("formal","diagnostic"), resume=a.resume,
              interrupt=mode=="interrupt", diagnostic=mode=="diagnostic")


def launch(a, mode, resume=None, expected=0):
    args = [sys.executable, "-B", "-u", "-m", "sim.g5_train", mode, str(a.root),
            str(a.inputs), str(a.out/mode)]
    if resume:
        args.append(str(resume))
    child(a.out, mode, args, expected=expected)


def smoke(a):
    launch(a, "full")
    launch(a, "half")
    base = a.out/"half/step-0002.pt"
    launch(a, "restart", base)
    prove(records(a.out/"full/updates.jsonl"), records(a.out/"half/updates.jsonl") +
          records(a.out/"restart/updates.jsonl"))
    for name in ("full", "restart"):
        data, _ = read_state(a.out/name/"step-0004.pt")
        if name=="full":
            proof = data["proof"]
        else:
            require(data["proof"] == proof, "Different final smoke state")
    launch(a, "interrupt", expected=73)
    partial = a.out/"interrupt/step-0002.partial"
    require(partial.stat().st_size > 0 and not partial.with_suffix(".json").exists(), "Interrupted write")
    with writer(a.out):
        launch(a, "competition", expected=42)
    state, _ = read_state(base)
    exp = state["experiment"]
    refused = {}
    for field, bad in (("seed", 1), ("stage", "G4"), ("TEST_ONLY", False),
                       ("source", "changed"), ("code", {}), ("split", {})):
        altered = {**state, "experiment": {**exp, field: bad}}
        altered["proof"] = checksum({k:v for k,v in altered.items() if k!="proof"})
        try:
            validate(altered, exp)
        except ValueError as e:
            refused[field] = str(e)
        else:
            raise AssertionError(field)
    altered = {**state, "position": 1}
    dst = a.out/"mutated.pt"
    publish(dst, altered)
    try:
        validate(read_state(dst)[0], exp)
    except ValueError as e:
        refused["position"] = str(e)
    else:
        raise AssertionError("Mutation accepted")
    for file in (partial, a.out/"missing.pt"):
        try:
            read_state(file)
        except (OSError, ValueError) as e:
            refused[file.name] = str(e)
        else:
            raise AssertionError("Invalid load")
    write_json(a.out/"complete.json", dict(TEST_ONLY=True, proof=proof, code=revision(),
                                          receipt=digest(a.inputs/"receipt.json"), rejected=refused,
                                          kst=stamp(), step=4, exact=True))


def execute(a):
    a.out.mkdir()
    if a.command == "resume-smoke":
        return smoke(a)
    if a.command == "train":
        require(a.device=="cuda", "GPU required")
        qualification = read_json(a.smoke/"complete.json")
        require(qualification["code"]==revision() and qualification["step"]==4
                and qualification["exact"] is True and qualification["TEST_ONLY"] is True
                and qualification["receipt"]==digest(a.inputs/"receipt.json"), "Smoke or data changed")
        worker(a, "formal")
        launch(a, "diagnostic", a.out/f"step-{PER:04d}.pt")
        updates = records(a.out/"updates.jsonl")
        require(len(updates)==TOTAL-(read_state(a.resume)[0]["step"] if a.resume else 0),
                "Incomplete update log")
        if updates[0]["step"] <= PER+1:
            prove([r for r in updates if r["step"]==PER+1], records(a.out/"diagnostic/updates.jsonl"))
        write_json(a.out/"diagnostic.json", dict(step=PER+1, exact=updates[0]["step"]<=PER+1))
    elif a.command == "compare":
        initialize(a.device)
        if not a.inputs:
            a.inputs = a.checkpoint.parent.parent / "inputs"
        with Sources(a.root, a.cache, a.inputs) as src:
            src.load(read_json(a.inputs/"receipt.json"))
            model, _, marker = selected(a.checkpoint, a.device, src)
            write_json(a.out/"model.json", marker)
            compare(src, a.out, model, a.device)


if __name__ == "__main__":
    from argparse import Namespace
    mode, root, inputs, dest, *resume = sys.argv[1:]
    args = Namespace(root=Path(root), inputs=Path(inputs), out=Path(dest),
                     resume=Path(resume[0]) if resume else None)
    if mode=="competition":
        try:
            with writer(args.out.parent):
                raise AssertionError("Second writer admitted")
        except PermissionError as e:
            print(e)
            sys.exit(42)
    args.out.mkdir()
    worker(args, mode)

